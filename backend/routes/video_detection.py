import os, uuid
from flask import Blueprint, request
from backend import config as cfg
from backend.services import video_service
from backend.utils.responses import ok
from backend.utils.validators import ApiError, clamp_float, clamp_int, validate_video_header, safe_filename

bp = Blueprint("video", __name__)


@bp.post("/api/analyze/video")
def analyze_video():
    f = request.files.get("file")
    if f is None or not f.filename:
        raise ApiError("no_file", "No file uploaded. Send multipart/form-data with a 'file' field.", 400)
    name = safe_filename(f.filename, "video")
    head = f.stream.read(16); f.stream.seek(0)
    validate_video_header(name, head)
    every = clamp_float(request.form.get("every_n_seconds"), 0.25, 5.0, 1.0)
    maxf = clamp_int(request.form.get("max_frames"), 5, cfg.MAX_FRAMES, min(30, cfg.MAX_FRAMES))
    cfg.UPLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cfg.UPLOAD_TMP_DIR / f"{uuid.uuid4().hex}{os.path.splitext(name)[1].lower()}"   # server-generated name, never the client's
    f.save(str(tmp))                                                                     # streamed to disk, not held in RAM
    if tmp.stat().st_size > cfg.MAX_VIDEO_MB * 1024 * 1024:
        os.unlink(tmp); raise ApiError("file_too_large", f"Video exceeds the {cfg.MAX_VIDEO_MB} MB limit.", 413)
    jid = video_service.submit(str(tmp), name, every, maxf)
    return ok({"job_id": jid, "status_url": f"/api/jobs/{jid}"}, 202)


@bp.get("/api/jobs/<job_id>")
def job(job_id):
    return ok(video_service.get(job_id))
