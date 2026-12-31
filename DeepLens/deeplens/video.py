"""Streaming video frame extraction + aggregation (never loads the whole video)."""
from __future__ import annotations
import cv2
import numpy as np
import config

def iter_frames(path: str, every_n_seconds: float = 1.0, max_frames: int = config.MAX_FRAMES):
    """Yield (frame_index, timestamp_s, bgr) sampling roughly every N seconds using seek."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * every_n_seconds)))
    idx, n = 0, 0
    try:
        while idx < total and n < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, idx / fps, frame
            n += 1
            idx += step
    finally:
        cap.release()

def aggregate(fake_probs: list[float], t_real: float = 0.5, t_fake: float = 0.5, out_of_domain: int = 0) -> dict:
    """Video score = mean of the calibrated frame-level FAKE probabilities (soft vote), turned into REAL / FAKE / UNCERTAIN with the model's own thresholds.
    Frames of one video are strongly correlated, so the mean is NOT n independent observations and no frame-count based confidence is claimed.
    If most frames lie outside the validated image domain the video is reported UNCERTAIN."""
    if not fake_probs:
        raise ValueError("No scores to aggregate.")
    from .evaluate import decide
    p = np.asarray(fake_probs, float); mean = float(p.mean())
    label = "UNCERTAIN" if out_of_domain > len(p) / 2 else decide(mean, t_real, t_fake)
    return {"fake_prob": mean, "real_prob": 1 - mean, "label": label, "fake_frame_ratio": float((p >= t_fake).mean()), "n_frames": int(len(p)), "out_of_domain_frames": int(out_of_domain)}


def video_metadata(path: str) -> dict:
    """Read fps / frame count / resolution / duration with OpenCV (no frames are decoded)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": round(fps, 2), "frames": n, "width": w, "height": h,
            "duration_s": round(n / fps, 2) if fps > 0 else 0.0}


def face_stats(rows: list[dict]) -> dict:
    """How missing / multiple faces were handled, for the results panel and the report."""
    sampled = len(rows); scored = [r for r in rows if r.get("face")]
    return {"sampled_frames": sampled, "frames_with_face": len(scored), "frames_without_face": sampled - len(scored),
            "frames_with_multiple_faces": sum(1 for r in scored if r.get("n_faces", 1) > 1)}
