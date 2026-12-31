"""Downloadable analysis reports (JSON for machines, TXT for people)."""
from __future__ import annotations
from datetime import datetime
import json
import config
from .info import best_info

DISCLAIMER = ("Model outputs are probabilistic estimates, not proof of authenticity or manipulation. "
              "Grad-CAM highlights influential regions and does not independently prove a fake.")


def _model_block() -> dict:
    info = best_info() or {}
    return {"model_version": config.MODEL_VERSION, "architecture": info.get("arch", "unknown") + " (PyTorch)", "run_id": info.get("run_id"),
            "data_regime": info.get("data_kind"), "test_metrics": info.get("test")}


def image_dict(filename: str, pred, meta: dict | None = None) -> dict:
    meta = meta or {}
    return {"type": "image", "filename": filename, "analysis_date": datetime.now().isoformat(timespec="seconds"),
            "prediction": pred.label, "real_probability": round(pred.real_prob, 4), "fake_probability": round(pred.fake_prob, 4),
            "face_detected": pred.box is not None, "face_box_xywh": list(pred.box) if pred.box else None,
            "image": {k: meta.get(k) for k in ("width", "height", "size_kb")}, "processing_seconds": meta.get("seconds"),
            "model": _model_block(), "disclaimer": DISCLAIMER}


def image_report(filename: str, pred, meta: dict | None = None) -> str:
    return json.dumps(image_dict(filename, pred, meta), indent=2)


def video_dict(filename: str, agg: dict, rows: list[dict], params: dict, extra: dict | None = None) -> dict:
    extra = extra or {}
    return {"type": "video", "filename": filename, "analysis_date": datetime.now().isoformat(timespec="seconds"),
            "video_prediction": agg["label"], "mean_fake_probability": round(agg["fake_prob"], 4),
            "fake_frame_ratio": round(agg["fake_frame_ratio"], 4), "frames_analysed": agg["n_frames"],
            "aggregation": "mean of frame-level FAKE probabilities (threshold 0.5)",
            "face_handling": "largest face per frame is analysed; frames without a detectable face are skipped and not scored",
            "face_statistics": extra.get("face_stats"), "video": extra.get("metadata"), "processing_seconds": extra.get("seconds"),
            "sampling": params, "frames": rows, "model": _model_block(), "disclaimer": DISCLAIMER}


def video_report(filename: str, agg: dict, rows: list[dict], params: dict, extra: dict | None = None) -> str:
    return json.dumps(video_dict(filename, agg, rows, params, extra), indent=2)


def to_text(d: dict) -> str:
    """Human-readable summary of an image or video report dict."""
    L = [f"DeepLens analysis report", f"{config.TAGLINE}", "=" * 54, f"File      : {d['filename']}", f"Type      : {d['type']}",
         f"Date      : {d['analysis_date']}", f"Model     : {d['model'].get('architecture')} [{d['model'].get('model_version')}]"]
    if d["model"].get("data_regime") == "smoke_test" or d["model"].get("data_kind") == "smoke_test":
        L.append("WARNING   : model trained on SYNTHETIC smoke-test data - predictions are meaningless")
    if d["type"] == "image":
        L += [f"Result    : {d['prediction']}", f"P(REAL)   : {d['real_probability']:.2%}", f"P(FAKE)   : {d['fake_probability']:.2%}",
              f"Preprocess: {d.get('preprocessing', {}).get('mode', 'n/a')}", f"Seconds   : {d.get('processing_seconds')}"]
    else:
        L += [f"Result    : {d['video_prediction']} (video-level estimate)", f"Mean P(FAKE)      : {d['mean_fake_probability']:.2%}",
              f"Frames flagged FAKE: {d['fake_frame_ratio']:.0%}", f"Frames analysed   : {d['frames_analysed']}",
              f"Method    : {d['aggregation']}", f"Faces     : {d['face_handling']}"]
    L += ["", "NOTE: " + d["disclaimer"]]
    return "\n".join(L)
