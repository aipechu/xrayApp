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

# Use a tmp directory inside the container/app and ensure it exists
UPLOAD_DIR = os.path.join(os.getcwd(), "tmp")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Turn segmentation ON/OFF via env var
ENABLE_SEGMENTATION = os.environ.get("ENABLE_SEGMENTATION", "0") == "1"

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
      Uses TorchXRayVision's built-in auto-downloaded weights.
    - Segmentation (PSPNet) is OPTIONAL, controlled by ENABLE_SEGMENTATION.
      PSPNet is instantiated directly and TorchXRayVision will manage its own
      weight download/cache. We do NOT manage any weights path here.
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

        # DenseNet with auto-downloaded weights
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
        _rad_cache["initialized"] = True
        raise err from e

    # ---- 2) OPTIONAL segmentation stack (non-fatal) ----
    _torch = _rad_cache["torch"]
    _xrv = _rad_cache["xrv"]

    transform_seg = None
    segmentation_model = None

    if ENABLE_SEGMENTATION:
        try:
            import torchvision.transforms as _T

            print(
                "[INFO] ENABLE_SEGMENTATION=1, using TorchXRayVision PSPNet with "
                "auto-managed weights (no manual weight path)."
            )

            transform_seg = _T.Compose(
                [
                    _xrv.datasets.XRayCenterCrop(),
                    _xrv.datasets.XRayResizer(512),
                ]
            )

            # PSPNet constructed directly; TorchXRayVision handles weights internally.
            segmentation_model = _xrv.baseline_models.chestx_det.PSPNet()
            segmentation_model.eval()

            print("[INFO] PSPNet segmentation model initialized (auto-downloaded weights).")

        except Exception:
            traceback.print_exc()
            print(
                "[WARN] PSPNet segmentation model failed to initialize. "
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


def load_dicom_as_uint8(path: str) -> np.ndarray:
    """
    Load a DICOM file and return a 2D uint8 image suitable for display
    and for TorchXRayVision normalization (0–255).
    This includes slope/intercept, windowing and MONOCHROME1 handling.
    """
    from pydicom import dcmread

    d = dcmread(path)
    img = d.pixel_array.astype(np.float32)

    # Rescale slope/intercept if present
    slope = float(getattr(d, "RescaleSlope", 1.0))
    intercept = float(getattr(d, "RescaleIntercept", 0.0))
    img = img * slope + intercept

    # Windowing
    wc = getattr(d, "WindowCenter", None)
    ww = getattr(d, "WindowWidth", None)

    # Handle MultiValue (lists) from pydicom if present
    try:
        if hasattr(wc, "__len__"):
            wc = float(wc[0])
        else:
            wc = float(wc)
    except Exception:
        wc = None

    try:
        if hasattr(ww, "__len__"):
            ww = float(ww[0])
        else:
            ww = float(ww)
    except Exception:
        ww = None

    # Default "lung-ish" window if none provided
    if wc is not None and ww is not None:
        low = wc - ww / 2.0
        high = wc + ww / 2.0
    else:
        low, high = -1000.0, 400.0

    img = np.clip(img, low, high)
    img = (img - low) / (high - low + 1e-6)  # -> [0,1]

    # Invert MONOCHROME1
    photometric = getattr(d, "PhotometricInterpretation", "").upper()
    if "MONOCHROME1" in photometric:
        img = 1.0 - img

    # To uint8
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    return img


def predict_xray_full(image_path: str) -> dict:
    """
    Run classification always, and segmentation only if segmentation_model exists.

    Returns:
        {
          "predictions": { pathology_name: probability_float, ... },
          "segmentation": { target_name: base64_png_mask, ... },  # may be {}
          "base_image": base64_png_png_of_original_image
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

    # ------------------------------------------------------------------
    # 1) Load image in a display-friendly uint8 form (preview_uint8)
    # ------------------------------------------------------------------
    ext = os.path.splitext(image_path)[1].lower()

    if ext == ".dcm":
        # DICOM: windowed, MONOCHROME1 handled, 0–255 uint8
        img_raw = load_dicom_as_uint8(image_path)  # 2D uint8
    else:
        # Standard image formats
        try:
            img_raw = skio.imread(image_path)
        except Exception:
            # Fallback with PIL
            img_raw = np.array(Image.open(image_path).convert("L"))

        # Convert to grayscale if RGB
        if img_raw.ndim == 3:
            img_raw = img_raw.mean(axis=2)

        img_raw = img_raw.astype(np.uint8)

    # This is the image we will show in preview and use for overlays
    preview_uint8 = img_raw.copy()
    H, W = preview_uint8.shape

    # ------------------------------------------------------------------
    # 2) Build model input with TorchXRayVision normalization
    #    (normalize expects 0–255 image)
    # ------------------------------------------------------------------
    img_norm = xrv.datasets.normalize(img_raw, 255)  # dataset-normalized float

    # Single channel [1, H, W]
    img_norm = img_norm.astype(np.float32)
    if img_norm.ndim == 3:
        # Safety: force grayscale if something slipped through
        img_norm = img_norm.mean(axis=2)
    img_norm = img_norm[None, ...]  # (1, H, W)

    # Classification preprocessing
    cls_img = transform_cls(img_norm)  # (1, 224, 224)
    cls_tensor = torch.from_numpy(cls_img).unsqueeze(0)  # (1, 1, 224, 224)

    # ------------------------------------------------------------------
    # 3) Run classification
    # ------------------------------------------------------------------
    with torch.no_grad():
        cls_out = classification_model(cls_tensor).squeeze().cpu().numpy()

    preds = {
        pathology: float(score)
        for pathology, score in zip(classification_model.pathologies, cls_out)
    }

    # ------------------------------------------------------------------
    # 4) Run segmentation (optional, failure-safe)
    # ------------------------------------------------------------------
    masks_b64 = {}

    if segmentation_model is not None and transform_seg is not None:
        try:
            seg_img = transform_seg(img_norm)  # (1, 512, 512)
            seg_tensor = torch.from_numpy(seg_img).unsqueeze(0)  # (1, 1, 512, 512)

            with torch.no_grad():
                seg_out = segmentation_model(seg_tensor)  # (1, C, Hs, Ws)

            seg_prob = torch.sigmoid(seg_out).squeeze(0).cpu().numpy()  # (C, Hs, Ws)
            seg_mask = (seg_prob > 0.5).astype(np.uint8) * 255          # (C, Hs, Ws)

            for i, target in enumerate(getattr(segmentation_model, "targets", [])):
                mimg = seg_mask[i]  # (Hs, Ws)
                # Resize mask to match preview dimensions so overlay aligns correctly
                pil_mask = Image.fromarray(mimg).resize((W, H), resample=Image.BILINEAR)
                buf = io.BytesIO()
                pil_mask.save(buf, format="PNG")
                masks_b64[target] = base64.b64encode(buf.getvalue()).decode("ascii")

        except Exception:
            traceback.print_exc()
            # On any segmentation failure, just skip masks
            masks_b64 = {}

    # ------------------------------------------------------------------
    # 5) Encode base image for front-end preview (PNG)
    # ------------------------------------------------------------------
    pil_base = Image.fromarray(preview_uint8)
    buf_base = io.BytesIO()
    pil_base.save(buf_base, format="PNG")
    base_image_b64 = base64.b64encode(buf_base.getvalue()).decode("ascii")

    return {
        "predictions": preds,
        "segmentation": masks_b64,  # may be {} but always present
        "base_image": base_image_b64,
    }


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
        "segmentation": { target_name: base64_png_mask, ... },
        "base_image": base64_png_base_xray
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
