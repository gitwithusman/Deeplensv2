"""Upload validation."""
from pathlib import Path
import cv2
import config

class ValidationError(ValueError):
    pass

def validate_image(name: str, data: bytes):
    ext = Path(name).suffix.lower()
    if ext not in config.IMAGE_EXTS:
        raise ValidationError(f"Unsupported image type '{ext}'. Use JPG, JPEG or PNG.")
    if len(data) == 0:
        raise ValidationError("The uploaded file is empty.")
    if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
        raise ValidationError(f"Image exceeds the {config.MAX_IMAGE_MB} MB limit.")

def validate_video(name: str, path: str):
    ext = Path(name).suffix.lower()
    if ext not in config.VIDEO_EXTS:
        raise ValidationError(f"Unsupported video type '{ext}'. Use MP4, AVI or MOV.")
    size_mb = Path(path).stat().st_size / 1024 / 1024
    if size_mb > config.MAX_VIDEO_MB:
        raise ValidationError(f"Video exceeds the {config.MAX_VIDEO_MB} MB limit ({size_mb:.1f} MB).")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValidationError("The video could not be opened. The file may be corrupt.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if fps <= 0 or n <= 0:
        raise ValidationError("Could not read video metadata (fps/frame count).")
    if n / fps > config.MAX_VIDEO_SECONDS:
        raise ValidationError(f"Video is longer than {config.MAX_VIDEO_SECONDS} s ({n/fps:.0f} s).")
