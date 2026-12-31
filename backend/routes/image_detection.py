from flask import Blueprint, request
from backend.services import image_service
from backend.utils.responses import ok
from backend.utils.validators import ApiError

bp = Blueprint("image", __name__)


def _file():
    f = request.files.get("file")
    if f is None or not f.filename:
        raise ApiError("no_file", "No file uploaded. Send multipart/form-data with a 'file' field.", 400)
    return f


@bp.post("/api/analyze/image")
def analyze_image():
    f = _file()
    data = f.read()
    return ok(image_service.analyze(data, f.filename, gradcam=request.form.get("gradcam", "1") != "0", task=request.form.get("task", "ai_generated")))


@bp.post("/api/gradcam")
def gradcam_only():
    """Grad-CAM explanation only (same inference path, returns just the explanation images + probabilities)."""
    f = _file()
    r = image_service.analyze(f.read(), f.filename, gradcam=True, task=request.form.get("task", "ai_generated"))
    return ok({"prediction": r["prediction"], "real_probability": r["real_probability"], "fake_probability": r["fake_probability"],
               "images": {k: v for k, v in r["images"].items() if k in ("face", "heatmap", "overlay")},
               "uncertainty": r.get("uncertainty"), "note": "Grad-CAM highlights regions that influenced the prediction; it does not prove authenticity or manipulation."})
