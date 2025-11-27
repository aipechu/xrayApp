import os
import io
import base64
import tempfile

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

# Lazy-load heavy radiology dependencies and models only when used
_rad_cache = {"initialized": False, "error": None}

app = Flask(__name__)
# Allow browser calls from any origin (you can restrict this to your domain later)
CORS(app, resources={r"/*": {"origins": "*"}})

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _load_radiology_stack():
    """
    Lazily import torch / torchxrayvision / skimage and load models.
    Cached in _rad_cache so it's done only once per container instance.
    """
    if _rad_cache["initialized"]:
        if _rad_cache["error"] is not None:
            raise _rad_cache["error"]
        return (
            _rad_cache["torch"],
            _rad_cache["xrv"],
            _rad_cache["skio"],
            _rad_cache["transform_cls"],
            _rad_cache["transform_seg"],
            _rad_cache["classification_model"],
            _rad_cache["segmentation_model"],
        )

    try:
        import torch as _torch
        import torchxrayvision as _xrv
        import skimage.io as _skio
        import torchvision.transforms as _T

        # Classification preprocessing
        transform_cls = _T.Compose(
            [
                _xrv.datasets.XRayCenterCrop(),
                _xrv.datasets.XRayResizer(224),
            ]
        )
        # Segmentation preprocessing
        transform_seg = _T.Compose(
            [
                _xrv.datasets.XRayCenterCrop(),
                _xrv.datasets.XRayResizer(512),
            ]
        )

        # Classification model
        classification_model = _xrv.models.DenseNet(weights="densenet121-res224-all")
        classification_model.eval()

        # Segmentation model (PSPNet baseline from torchxrayvision)
        segmentation_model = _xrv.baseline_models.chestx_det.PSPNet()
        segmentation_model.eval()

        _rad_cache.update(
            {
                "initialized": True,
                "error": None,
                "torch": _torch,
                "xrv": _xrv,
                "skio": _skio,
                "transform_cls": transform_cls,
                "transform_seg": transform_seg,
                "classification_model": classification_model,
                "segmentation_model": segmentation_model,
            }
        )

        return (
            _torch,
            _xrv,
            _skio,
            transform_cls,
            transform_seg,
            classification_model,
            segmentation_model,
        )

    except Exception as e:
        _rad_cache.update(
            {
                "initialized": True,
                "error": RuntimeError(
                    "Radiology analysis dependencies failed to load. "
                    "Please install: torch, torchvision, scikit-image, torchxrayvision."
                ),
            }
        )
        raise _rad_cache["error"] from e


def load_dicom_as_array(path: str) -> np.ndarray:
    from pydicom import dcmread

    d = dcmread(path)
    img = d.pixel_array.astype(float) * d.RescaleSlope + d.RescaleIntercept
    img = np.clip(img, -1000, 400)
    img = (img + 1000) / 1400.0
    return img


def predict_xray_full(image_path: str) -> dict:
    """
    Run classification + segmentation.

    Returns:
        {
          "predictions": { pathology_name: probability_float, ... },
          "segmentation": { target_name: base64_png_mask, ... }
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

    # Segmentation preprocessing
    seg_img = transform_seg(img)  # (1,512,512)
    seg_tensor = torch.from_numpy(seg_img).unsqueeze(0)

    # Run classification
    with torch.no_grad():
        cls_out = classification_model(cls_tensor).squeeze().cpu().numpy()

    preds = {
        pathology: float(score)
        for pathology, score in zip(classification_model.pathologies, cls_out)
    }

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
            # For production, you may want to hide internal error messages
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "File type not allowed"}), 400


@app.route("/health", methods=["GET"])
def health():
    """
    Simple health check endpoint.
    """
    return jsonify({"status": "ok"}), 200


# -------------------------------------------------------------------
# Main entrypoint (for local testing)
# -------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
