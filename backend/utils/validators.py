"""Upload validation: extension + magic bytes + size + dimensions. Never trusts the client file name."""
from __future__ import annotations
import io, os, re
from pathlib import Path
from PIL import Image
import config as core
from backend import config as cfg


class ApiError(Exception):
    """An error with an HTTP status and a stable machine-readable code (shown to the user)."""
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message); self.code, self.message, self.status = code, message, status


def safe_filename(name: str | None, default: str = "upload") -> str:
    """Display-only name: basename, restricted charset, bounded length. Never used to build a filesystem path."""
    base = os.path.basename((name or "").replace("\\", "/")) or default
    base = re.sub(r"[^A-Za-z0-9._ \-()]", "_", base)[:100]
    return base or default


def _ext(name: str) -> str:
    return Path(name).suffix.lower()


def validate_image_bytes(name: str, data: bytes) -> tuple[int, int]:
    """Return (width, height) or raise ApiError."""
    if _ext(name) not in core.IMAGE_EXTS:
        raise ApiError("unsupported_type", "Unsupported image type. Use JPG, JPEG or PNG.", 415)
    if not data:
        raise ApiError("empty_file", "The uploaded file is empty.", 400)
    if len(data) > cfg.MAX_IMAGE_MB * 1024 * 1024:
        raise ApiError("file_too_large", f"Image exceeds the {cfg.MAX_IMAGE_MB} MB limit.", 413)
    if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        raise ApiError("invalid_image", "The file content is not a JPEG or PNG image.", 415)
    try:
        with Image.open(io.BytesIO(data)) as im:        # reads the header only
            w, h = im.size
    except Exception:
        raise ApiError("invalid_image", "The file could not be read as an image (it may be corrupt).", 422)
    if w < 32 or h < 32:
        raise ApiError("image_too_small", "The image is too small (minimum 32 × 32 pixels).", 422)
    if max(w, h) > cfg.MAX_IMAGE_SIDE or w * h > 100_000_000:
        raise ApiError("image_too_large", f"Image dimensions exceed the safe limit ({cfg.MAX_IMAGE_SIDE}px per side).", 413)
    return w, h


def validate_video_header(name: str, head: bytes) -> None:
    ext = _ext(name)
    if ext not in core.VIDEO_EXTS:
        raise ApiError("unsupported_type", "Unsupported video type. Use MP4, AVI or MOV.", 415)
    ok = (ext in (".mp4", ".mov") and (head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")) ) or \
         (ext == ".avi" and head[:4] == b"RIFF" and head[8:12] == b"AVI ")
    if not ok:
        raise ApiError("invalid_video", "The file content does not look like a valid MP4/AVI/MOV video.", 415)


def clamp_float(v, lo: float, hi: float, default: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, x))


def clamp_int(v, lo: int, hi: int, default: int) -> int:
    try:
        x = int(float(v))
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, x))
