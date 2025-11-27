import os
import io
import base64
import tempfile
import traceback

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "dcm"}
UPLOAD_DIR = tempfile.gettempdir()

# Turn segmentation ON/OFF via env var
ENABLE_SEGMENTATION = os.environ.get("ENABLE_SEGMENTATION", "0") == "1"

# Optional: local PSPNet weights path (your pspnet_chestxray_best_model_4.pth)
PSPNET_WEIGHTS_PATH = os.environ.get("PSPNET_WEIGHTS_PATH", "")

# Lazy-load heavy radiology dependencies and models only when used
_rad_cache = {"initialized": False, "error": None}

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _load_radiology_stack():
    """
    Lazily import torch / torchxrayvision / skimage and load models.
    - Classification (DenseNet) MUST load for the API to work.
    - Segmentation (PSPNet) is OPTIONAL, controlled by:
        ENABLE_SEGMENTATION + PSPNET_WEIGHTS_PATH
      Any segmentation failure is logged but non-fatal.
    """
    if _rad_cache["initialized"]:
        if _rad_cache["error"] is not None:
            raise _rad_cache["error"]
        return (
            _rad_cache["torch"],
            _rad_cache["xrv"],
            _rad_cache["skio"],
            _rad_cache["transform_cls"],
            _rad_cache.get("transform_seg"),
            _rad_cache["classification_model"],
            _rad_cache.get("segmentation_model"),
        )

    # ---- 1) Classification stack (fatal if it fails) ----
    try:
        import torch as _torch
        import torchxrayvision as _xrv
        import skimage.io as _skio
        import torchvision.transforms as _T

        transform_cls = _T.Compose(
            [
                _xrv.datasets.XRayCenterCrop(),
                _xrv.datasets.XRayResizer(224),
            ]
        )

        classification_model = _xrv.models.DenseNet(weights="densenet121-res224-all")
        classification_model.eval()

        _rad_cache.update(
            {
                "initialized": True,
                "error": None,
                "torch": _torch,
                "xrv": _xrv,
                "skio": _skio,
                "transform_cls": transform_cls,
                "classification_model": classification_model,
                "transform_seg": None,
                "segmentation_model": None,
            }
        )

    except Exception as e:
        traceback.print_exc()
        err = RuntimeError(
            "Radiology analysis dependencies for classification failed to load. "
            "Please ensure torch, torchvision, scikit-image, torchxrayvision are installed."
        )
        _rad_cache["error"] = err
        raise err from e

    # ---- 2) OPTIONAL segmentation stack (non-fatal) ----
    _torch = _rad_cache["torch"]
    _xrv = _rad_cache["xrv"]
    _skio = _rad_cache["skio"]

    transform_seg = None
    segmentation_model = None

    if ENABLE_SEGMENTATION:
        try:
            import torchvision.transforms as _T

            if not PSPNET_WEIGHTS_PATH or not os.path.exists(PSPNET_WEIGHTS_PATH):
                print(
                    f"[WARN] ENABLE_SEGMENTATION=1 but PSPNET_WEIGHTS_PATH='{PSPNET_WEIGHTS_PATH}' "
                    "is not a valid file. Segmentation will be disabled."
                )
            else:
                print(f"[INFO] ENABLE_SEGMENTATION=1, loading PSPNet weights from {PSPNET_WEIGHTS_PATH}")

                transform_seg = _T.Compose(
                    [
                        _xrv.datasets.XRayCenterCrop(),
                        _xrv.datasets.XRayResizer(512),
                    ]
                )

                # Your torchxrayvision version: PSPNet() takes NO 'weights' kwarg
                segmentation_model = _xrv.baseline_models.chestx_det.PSPNet()

                import torch as torch_mod
                state = torch_mod.load(PSPNET_WEIGHTS_PATH, map_location="cpu")
                segmentation_model.load_state_dict(state)
                segmentation_model.eval()

                print("[INFO] PSPNet segmentation model loaded successfully.")

        except Exception:
            traceback.print_exc()
            print(
                "[WARN] PSPNet segmentation model failed to load. "
                "Segmentation will be disabled; classification will still work."
            )
            transform_seg = None
            segmentation_model = None
    else:
        print(
            "[INFO] ENABLE_SEGMENTATION is not 1. "
            "Segmentation (heatmaps) is disabled; classification only."
        )

    _rad_cache["transform_seg"] = transform_seg
    _rad_cache["segmentation_model"] = segmentation_model

    return (
        _rad_cache["torch"],
        _rad_cache["xrv"],
        _rad_cache["skio"],
        _rad_cache["transform_cls"],
        transform_seg,
        _rad_cache["classification_model"],
        segmentation_model,
    )


def load_dicom_as_array(path: str) -> np.ndarray:
    from pydicom import dcmread

    d = dcmread(path)
    img = d.pixel_array.astype(float) * d.RescaleSlope + d.RescaleIntercept
    img = np.clip(img, -1000, 400)
    img = (img + 1000) / 1400.0
    return img


def predict_xray_full(image_path: str) -> dict:
    """
    Run classification always, and segmentation only if segmentation_model exists.

    Returns:
        {
          "predictions": { pathology_name: probability_float, ... },
          "segmentation": { target_name: base64_png_mask, ... }   # may be {}
        }
    """
    (
        torch,
        xrv,
        skio,
        transform_cls,
        transform_seg,
        classification_model,
        segmentation_model,
    ) = _load_radiology_stack()

    # Load image
    ext = image_path.rsplit(".", 1)[1].lower()
    if ext == "dcm":
        img = load_dicom_as_array(image_path)
    else:
        try:
            img = skio.imread(image_path)
        except Exception:
            img = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)
        img = xrv.datasets.normalize(img, 255)

    # Single channel
    if img.ndim == 3:
        img = img.mean(axis=2)
    img = img.astype(np.float32)[None, ...]  # (1, H, W)

    # Classification preprocessing
    cls_img = transform_cls(img)  # (1,224,224)
    cls_tensor = torch.from_numpy(cls_img).unsqueeze(0)

    # Run classification
    with torch.no_grad():
        cls_out = classification_model(cls_tensor).squeeze().cpu().numpy()

    preds = {
        pathology: float(score)
        for pathology, score in zip(classification_model.pathologies, cls_out)
    }

    # If no segmentation model, return predictions only
    if segmentation_model is None or transform_seg is None:
        return {"predictions": preds, "segmentation": {}}

    # Segmentation preprocessing
    seg_img = transform_seg(img)  # (1,512,512)
    seg_tensor = torch.from_numpy(seg_img).unsqueeze(0)

    # Run segmentation
    with torch.no_grad():
        seg_out = segmentation_model(seg_tensor)  # (1, C, H, W)
    seg_prob = torch.sigmoid(seg_out).squeeze(0).cpu().numpy()  # (C, H, W)

    # Binarize at 0.5 and encode masks as base64 PNG
    seg_mask = (seg_prob > 0.5).astype(np.uint8) * 255
    masks_b64 = {}
    for i, target in enumerate(segmentation_model.targets):
        mimg = seg_mask[i]
        pil_img = Image.fromarray(mimg)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        masks_b64[target] = base64.b64encode(buf.getvalue()).decode("ascii")

    return {"predictions": preds, "segmentation": masks_b64}


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------

@app.route("/analyze_xray", methods=["POST"])
def analyze_xray():
    """
    Accepts: multipart/form-data with file field "image"
    Returns:
      {
        "predictions": { pathology_name: probability, ... },
        "segmentation": { target_name: base64_png_mask, ... }
      }
    """
    if "image" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_DIR, filename)
        file.save(filepath)

        try:
            result = predict_xray_full(filepath)
            return jsonify(result)
        except FileNotFoundError as fnf:
            return jsonify({"error": str(fnf)}), 404
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "File type not allowed"}), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
