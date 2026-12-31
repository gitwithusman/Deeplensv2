"""Face detection, cropping and tensor conversion (OpenCV)."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import config

_CASCADE = None
_CASCADE_NAME = "haarcascade_frontalface_default.xml"


def _cascade_candidates():
    """Where the Haar cascade may live. OpenCV 5 pip wheels do not always bundle it,
    so the project vendors a copy in assets/ as a guaranteed fallback."""
    paths = []
    data = getattr(cv2, "data", None)
    if data is not None and getattr(data, "haarcascades", None):
        paths.append(Path(data.haarcascades) / _CASCADE_NAME)
    paths.append(config.ASSETS_DIR / _CASCADE_NAME)
    return paths


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        for p in _cascade_candidates():
            if p.exists():
                c = cv2.CascadeClassifier(str(p))
                if not c.empty():
                    _CASCADE = c
                    break
        if _CASCADE is None:
            raise RuntimeError("Face-detector file (haarcascade_frontalface_default.xml) not found. "
                               "Restore assets/haarcascade_frontalface_default.xml or reinstall opencv-python.")
    return _CASCADE


def detect_face_info(bgr: np.ndarray, margin: float = 0.25):
    """Detect faces. Returns (crop_bgr, box, n_faces). The LARGEST face is analysed when several
    are present; n_faces lets callers report that multiple faces were found."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None, None, 0
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(margin * max(w, h))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(bgr.shape[1], x + w + m), min(bgr.shape[0], y + h + m)
    return bgr[y0:y1, x0:x1], (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), int(len(faces))


def detect_face(bgr: np.ndarray, margin: float = 0.25):
    """Return (crop_bgr, (x,y,w,h)) for the largest face, or (None, None)."""
    face, box, _ = detect_face_info(bgr, margin)
    return face, box


def resize_to(img_bgr: np.ndarray, size: int = config.IMG_SIZE) -> np.ndarray:
    """Resize a whole image to size x size (INTER_AREA when shrinking, INTER_CUBIC when enlarging, e.g. 32px -> 224px)."""
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (size, size), interpolation=interp)


resize_face = resize_to          # kept for the face-crop pipeline (same operation)


def bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def normalize_rgb(rgb: np.ndarray, mean=config.MEAN, std=config.STD) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 3xHxW array, scaled to 0-1 then (x - mean) / std (training-time normalisation)."""
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1)


def to_tensor(rgb: np.ndarray, mean=config.MEAN, std=config.STD):
    """RGB image -> float tensor of shape [1, 3, H, W] (a batch of one)."""
    import torch
    return torch.from_numpy(normalize_rgb(rgb, mean, std)).unsqueeze(0)


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The file could not be decoded as an image.")
    return img


def prepare_whole(bgr: np.ndarray, size: int = config.IMG_SIZE, mode: str = "center_crop") -> np.ndarray:
    """Whole-image mode (default for AI-image detection): no face detection. `center_crop` keeps the aspect ratio (largest centred square, then
    resize) so uploads are never stretched; `stretch` is the legacy behaviour. CIFAKE images are square, so both are identical for the training data."""
    if mode == "center_crop":
        h, w = bgr.shape[:2]; s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2; bgr = bgr[y0:y0 + s, x0:x0 + s]
    return bgr_to_rgb(resize_to(bgr, size))


def prepare_face(bgr: np.ndarray, require_face: bool = True, size: int = config.IMG_SIZE):
    """Face-crop mode (legacy deepfake models): detect, crop, resize. Returns (rgb, box)."""
    face, box = detect_face(bgr)
    if face is None:
        if require_face:
            raise ValueError("No face detected. Please upload a clear, front-facing photo of a face.")
        face, box = bgr, None
    return bgr_to_rgb(resize_to(face, size)), box
