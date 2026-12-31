"""AI Audio Detector - LOCKED (coming soon). Deliberately independent of the image model: no audio prediction is ever produced."""
from flask import Blueprint
from backend.utils.responses import ok, fail

bp = Blueprint("audio", __name__)


@bp.get("/api/audio/status")
def status():
    return ok({"available": False, "status": "coming_soon", "message": "AI Audio Detector is not available in this release.",
               "planned": "An independent audio classifier (own dataset, preprocessing and inference service) that estimates whether a recording may be synthetic."})


@bp.post("/api/audio/analyze")
def analyze():
    return fail("feature_locked", "The AI Audio Detector is not available yet. No audio analysis is performed.", 501)
