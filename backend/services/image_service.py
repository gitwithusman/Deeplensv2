"""Image analysis: validate -> decode -> model-specific preprocessing -> PyTorch inference -> softmax -> Grad-CAM -> report."""
from __future__ import annotations
import time
from datetime import datetime
import cv2
import config as core
from deeplens import preprocessing as pp, history
from deeplens.reports import DISCLAIMER
from deeplens.inference import SUPPORTED_TASKS, UNSUPPORTED_TASKS
from backend.services import model_service, report_service, gradcam_service as gc
from backend.utils.validators import ApiError, validate_image_bytes, safe_filename


_GRID = [["upper left", "upper centre", "upper right"], ["middle left", "centre", "middle right"], ["lower left", "lower centre", "lower right"]]


def cam_focus(cam) -> dict:
    """Summarise WHERE the Grad-CAM activation is strongest (computed from the real heatmap, 3x3 grid) - used by the chatbot."""
    import numpy as np
    h, w = cam.shape[:2]; mask = cam >= 0.6; frac = float(mask.mean())
    if not mask.any():
        return {"region": "centre", "strong_area_percent": 0.0, "spread": "diffuse"}
    ys, xs = np.nonzero(mask); cy, cx = float(ys.mean()) / h, float(xs.mean()) / w
    region = _GRID[min(2, int(cy * 3))][min(2, int(cx * 3))]
    return {"region": region, "strong_area_percent": round(frac * 100, 1), "spread": "concentrated" if frac < 0.2 else ("broad" if frac > 0.45 else "moderate")}


def faces_in(bgr) -> int:
    """Number of frontal faces (OpenCV Haar cascade on a <=480px copy). Used only to describe the scope of the analysis, never to change the label."""
    try:
        h, w = bgr.shape[:2]; k = 480 / max(h, w)
        small = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
        return int(pp.detect_face_info(small)[2] or 0)
    except Exception:
        return 0


def uncertainty_text(pred, det) -> str | None:
    if pred.label != "UNCERTAIN":
        return None
    if pred.reasons:
        return " ".join(pred.reasons) + " The model's scores are shown for transparency but are not reliable here."
    return (f"The model's calibrated P(FAKE) = {pred.fake_prob:.2f} lies between the REAL cut-off ({det.t_real:.2f}) and the FAKE cut-off ({det.t_fake:.2f}) selected on validation data, "
            "so the evidence is not strong enough to call this image REAL or FAKE.")


def analyze(data: bytes, filename: str | None, gradcam: bool = True, task: str = "ai_generated") -> dict:
    if task in UNSUPPORTED_TASKS:
        raise ApiError("unsupported_task", f"DeepLens does not support {UNSUPPORTED_TASKS[task]}: no model has been trained or validated for it. "
                       f"Supported task: {SUPPORTED_TASKS['ai_generated']}.", 422)
    if task not in SUPPORTED_TASKS:
        raise ApiError("unknown_task", f"Unknown task '{task}'. Supported: {', '.join(SUPPORTED_TASKS)}.", 400)
    name = safe_filename(filename, "image")
    w, h = validate_image_bytes(name, data)
    det = model_service.get_detector()                      # raises model_not_ready - never fakes a result
    t0 = time.perf_counter()
    try:
        bgr = pp.decode_image_bytes(data)
    except ValueError:
        raise ApiError("invalid_image", "The file could not be decoded as an image.", 422)
    try:
        pred = det.predict_bgr(bgr, with_cam=gradcam)       # the SAME preprocessing the model was trained with + calibrated REAL/FAKE/UNCERTAIN decision
    except ValueError as e:
        raise ApiError("no_face", str(e), 422)
    box, n_faces = pred.box, faces_in(bgr)
    secs = time.perf_counter() - t0
    shown = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
    if box is not None:
        x, y, bw, bh = box; cv2.rectangle(shown, (x, y), (x + bw, y + bh), (0, 217, 255), max(2, max(w, h) // 200))
    st = model_service.status()
    result = {
        "type": "image", "filename": name, "prediction": pred.label,
        "real_probability": round(pred.real_prob, 4), "fake_probability": round(pred.fake_prob, 4), "raw_fake_probability": round(pred.raw_fake_prob, 4),
        "uncertainty": uncertainty_text(pred, det),
        "decision": {"t_real": det.t_real, "t_fake": det.t_fake, "temperature": round(det.temperature, 3), "tta": det.tta, "in_validated_domain": pred.in_domain, "limitations": pred.reasons},
        "scope": {"task": "ai_generated", "supported_tasks": list(SUPPORTED_TASKS), "faces_detected": n_faces,
                  "note": ("Faces were found, but this model analyses the whole image for AI-generation evidence; it does NOT detect face-swap/face-manipulation." if n_faces else "Whole-image analysis for AI-generation evidence.")},
        "analysis_date": datetime.now().isoformat(timespec="seconds"), "processing_seconds": round(secs, 2),
        "image": {"width": w, "height": h, "size_kb": round(len(data) / 1024, 1), "format": name.rsplit(".", 1)[-1].upper()},
        "preprocessing": {"mode": det.mode, "model_input": f"{det.size}x{det.size}", "face_detection": "not used (whole-image model)" if box is None and det.mode == "whole_image" else f"{n_faces} face(s) found, largest used",
                          "steps": ["decode", f"resize to {det.size}x{det.size}" if det.mode == "whole_image" else "face detection + crop + resize", "scale to 0-1", "normalise (ImageNet mean/std)", "tensor [1, 3, %d, %d]" % (det.size, det.size)]},
        "model": {"architecture": det.arch, "model_version": core.MODEL_VERSION, "run_id": st.get("run_id"), "run_name": st.get("run_name"), "data_kind": st.get("data_kind"),
                  "source": det.source, "device": str(core.DEVICE), "input": f"{det.size}x{det.size}"},
        "disclaimer": DISCLAIMER,
        "images": {"original": gc.png_b64(shown, 900), "model_input": gc.png_b64(pred.face_rgb)},
    }
    if gradcam and pred.cam is not None:
        result["images"].update(gc.gradcam_payload(pred))
        result["gradcam_focus"] = cam_focus(pred.cam)
    stored = {k: v for k, v in result.items() if k != "images"}                 # reports keep metadata plus a small (<=320 px) preview for the PDF only
    stored["preview"] = {"original": gc.png_b64(shown, 320), "overlay": gc.png_b64(pred.overlay, 320) if pred.overlay is not None else None}
    stored["face_detected"] = box is not None
    result["report_id"] = report_service.save(stored)
    history.record("image", name, pred.label, pred.fake_prob, faces=1, duration_s=secs, model_version=det.arch)
    return result
