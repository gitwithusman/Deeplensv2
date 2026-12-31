"""Video analysis as background jobs: streamed frame sampling (never loads the whole video), per-frame face scoring,
mean-FAKE-probability aggregation. The temporary upload is always deleted when the job ends."""
from __future__ import annotations
import logging, os, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import config as core
from deeplens import video as dv, validation, history
from backend import config as cfg
from backend.services import model_service, report_service, gradcam_service as gc
from backend.utils.validators import ApiError, safe_filename

log = logging.getLogger("deeplens.video")
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-job")   # one heavy job at a time
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _purge() -> None:
    cutoff = time.time() - cfg.JOB_TTL_SECONDS
    with _lock:
        for k in [k for k, j in _jobs.items() if j["created"] < cutoff and j["status"] in ("done", "error")]:
            _jobs.pop(k, None)


def submit(tmp_path: str, filename: str | None, every: float, max_frames: int) -> str:
    """Validate the saved file and queue the analysis. Deletes the temp file itself on validation failure."""
    name = safe_filename(filename, "video")
    try:
        validation.validate_video(name, tmp_path)
        meta = dv.video_metadata(tmp_path)
        model_service.get_detector()                    # fail fast with a clear message if the model is not ready
    except validation.ValidationError as e:
        _rm(tmp_path); raise ApiError("invalid_video", str(e), 422)
    except ApiError:
        _rm(tmp_path); raise
    _purge()
    jid = uuid.uuid4().hex
    planned = min(max_frames, int(meta["duration_s"] / every) + 1)
    job = {"id": jid, "status": "queued", "created": time.time(), "progress": {"done": 0, "total": max(planned, 1)}, "result": None, "error": None,
           "filename": name}
    with _lock:
        _jobs[jid] = job
    _pool.submit(_run, job, tmp_path, name, every, max_frames, meta)
    return jid


def get(jid: str) -> dict:
    with _lock:
        j = _jobs.get(jid)
        if not j:
            raise ApiError("job_not_found", "Unknown or expired job.", 404)
        return {k: j[k] for k in ("id", "status", "progress", "result", "error", "filename")}


def _rm(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _run(job: dict, tmp_path: str, name: str, every: float, max_frames: int, meta: dict) -> None:
    t0 = time.perf_counter(); job["status"] = "running"
    try:
        det = model_service.get_detector()
        rows, thumbs = [], {}
        for k, (idx, ts, frame) in enumerate(dv.iter_frames(tmp_path, every, max_frames)):
            try:
                p = det.predict_bgr(frame, with_cam=False)           # same preprocessing as training + calibrated REAL/FAKE/UNCERTAIN per frame
                rgb, nf = p.face_rgb, None
            except ValueError:                                       # face-crop models only: frame without a usable face
                rows.append({"frame": idx, "time_s": round(ts, 2), "face": False, "n_faces": 0, "fake_prob": None, "label": "NO FACE"})
            else:
                rows.append({"frame": idx, "time_s": round(ts, 2), "face": True, "n_faces": nf or 0, "fake_prob": round(p.fake_prob, 4), "label": p.label, "in_domain": p.in_domain})
                thumbs[idx] = rgb
            job["progress"] = {"done": k + 1, "total": max(job["progress"]["total"], k + 1)}
        scored = [r for r in rows if r["face"]]
        if not scored:
            raise ApiError("no_frames", "No frame could be analysed, so no video-level prediction can be made. Try another video or a smaller sampling interval.", 422)
        agg = dv.aggregate([r["fake_prob"] for r in scored], det.t_real, det.t_fake, sum(1 for r in scored if not r.get("in_domain", True))); fs = dv.face_stats(rows); secs = time.perf_counter() - t0
        ordered = sorted(scored, key=lambda r: r["fake_prob"]); picks = []
        for r in ordered[:2] + ordered[-2:]:
            if r["frame"] not in [p["frame"] for p in picks]:
                picks.append(r)
        reps = [{"time_s": r["time_s"], "label": r["label"], "fake_prob": r["fake_prob"], "image": gc.png_b64(thumbs[r["frame"]])} for r in picks]
        st = model_service.status()
        result = {"type": "video", "filename": name, "analysis_date": datetime.now().isoformat(timespec="seconds"), "processing_seconds": round(secs, 2),
                  "video_prediction": agg["label"], "real_probability": round(agg["real_prob"], 4), "fake_probability": round(agg["fake_prob"], 4),
                  "mean_fake_probability": round(agg["fake_prob"], 4), "fake_frame_ratio": round(agg["fake_frame_ratio"], 4), "frames_analysed": agg["n_frames"],
                  "aggregation": f"mean of calibrated frame-level FAKE probabilities; REAL if <= {det.t_real}, FAKE if >= {det.t_fake}, otherwise UNCERTAIN. Frames of one video are correlated, so this is not a count of independent observations.",
                  "out_of_domain_frames": agg["out_of_domain_frames"], "scope": "frame-level image classifier applied to sampled frames; it is NOT a validated video-deepfake detector (no temporal or face-manipulation analysis).",
                  "face_handling": ("every sampled frame is resized and scored as a whole image (experimental: the image model applied to video frames)" if det.mode == "whole_image" else "largest face per frame is analysed; frames without a detectable face are skipped and not scored"),
                  "preprocess_mode": det.mode,
                  "face_statistics": fs, "video": meta, "sampling": {"every_n_seconds": every, "max_frames": max_frames},
                  "model": {"model_version": core.MODEL_VERSION, "architecture": det.arch, "run_id": st.get("run_id"), "data_kind": st.get("data_kind")},
                  "disclaimer": __import__("deeplens.reports", fromlist=["DISCLAIMER"]).DISCLAIMER}
        stored = dict(result); stored["frames"] = rows
        result.update({"frames": rows, "representative_frames": reps})
        result["report_id"] = report_service.save(stored)
        history.record("video", name, agg["label"], agg["fake_prob"], faces=fs["frames_with_face"], frames=agg["n_frames"], duration_s=secs, model_version=det.arch,
                       fake_frames=sum(1 for r in scored if r["label"] == "FAKE"))
        job["result"] = result; job["status"] = "done"
    except ApiError as e:
        job["error"] = {"code": e.code, "message": e.message}; job["status"] = "error"
    except Exception as e:
        log.exception("Video job failed"); job["error"] = {"code": "video_analysis_failed", "message": f"Video analysis failed: {type(e).__name__}"}; job["status"] = "error"
    finally:
        _rm(tmp_path)
