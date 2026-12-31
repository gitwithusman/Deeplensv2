"""Helpers that turn model outputs into browser-friendly images (base64 PNG)."""
from __future__ import annotations
import base64
import cv2
import numpy as np


def png_b64(rgb: np.ndarray, max_side: int | None = None) -> str:
    img = rgb
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2]); img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def gradcam_payload(pred) -> dict:
    """Original face | heatmap | overlay as data-URIs."""
    return {"face": png_b64(pred.face_rgb), "heatmap": png_b64(heatmap_rgb(pred.cam)), "overlay": png_b64(pred.overlay)}
