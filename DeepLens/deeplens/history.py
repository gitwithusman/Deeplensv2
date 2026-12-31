"""Persisted analysis history (metadata only — the uploaded image is never stored here).

One JSON object per line in data/history.jsonl. Used by the dashboard so counters survive a page
refresh. Nothing is generated or simulated: every row is written when a real analysis finishes."""
from __future__ import annotations
import json
from datetime import datetime
import config


def record(kind: str, filename: str, label: str, fake_prob: float, faces: int = 1,
           frames: int = 0, duration_s: float | None = None, model_version: str | None = None,
           fake_frames: int = 0) -> dict:
    row = {"time": datetime.now().isoformat(timespec="seconds"), "type": kind, "file": filename,
           "prediction": label, "fake_prob": round(float(fake_prob), 4), "faces": int(faces),
           "frames": int(frames), "fake_frames": int(fake_frames), "duration_s": None if duration_s is None else round(float(duration_s), 2),
           "model_version": model_version or config.MODEL_VERSION}
    try:
        config.HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(config.HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        pass  # history is a convenience; never break an analysis because the disk is read-only
    return row


def load() -> list[dict]:
    f = config.HISTORY_FILE
    if not f.exists():
        return []
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue   # skip a corrupted line instead of failing
    return rows


def clear() -> None:
    if config.HISTORY_FILE.exists():
        config.HISTORY_FILE.unlink()


def _confidence_stats(rows: list[dict]) -> dict:
    """Mean confidence = mean of max(P(FAKE), P(REAL)) over the stored analyses; bins count how many fall in each 10-point band (50-100 %)."""
    conf = [max(float(r["fake_prob"]), 1 - float(r["fake_prob"])) for r in rows if isinstance(r.get("fake_prob"), (int, float))]
    bins = [0] * 5
    for c in conf:
        bins[min(4, int((c - 0.5) * 10))] += 1
    return {"avg_confidence": (sum(conf) / len(conf)) if conf else None, "confidence_bins": bins}


def summary(rows: list[dict] | None = None) -> dict:
    rows = load() if rows is None else rows
    imgs = [r for r in rows if r["type"] == "image"]; vids = [r for r in rows if r["type"] == "video"]
    return {"images": len(imgs), "videos": len(vids),
            "real": sum(r["prediction"] == "REAL" for r in rows), "fake": sum(r["prediction"] == "FAKE" for r in rows), "uncertain": sum(r["prediction"] == "UNCERTAIN" for r in rows),
            "faces": sum(r.get("faces", 0) for r in imgs), "frames": sum(r.get("frames", 0) for r in vids),
            "fake_frames": sum(r.get("fake_frames", 0) for r in vids), "total": len(rows),
            **_confidence_stats(rows)}
