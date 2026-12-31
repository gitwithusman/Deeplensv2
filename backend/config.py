"""Backend settings. Paths and ML constants come from the project-level config.py (single source of truth);
server options can be overridden with environment variables or a .env file."""
from __future__ import annotations
import os
from pathlib import Path
import config as core

ROOT = core.ROOT


def _load_env_file() -> None:
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_env_file()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


HOST = os.environ.get("DEEPLENS_HOST", "127.0.0.1")
PORT = _int("DEEPLENS_PORT", 8000)
DEBUG = os.environ.get("DEEPLENS_DEBUG", "0") == "1"
MLFLOW_UI_URL = os.environ.get("DEEPLENS_MLFLOW_UI_URL", core.MLFLOW_UI_URL)
MAX_IMAGE_MB = _int("DEEPLENS_MAX_IMAGE_MB", core.MAX_IMAGE_MB)
MAX_VIDEO_MB = _int("DEEPLENS_MAX_VIDEO_MB", core.MAX_VIDEO_MB)
MAX_VIDEO_SECONDS = core.MAX_VIDEO_SECONDS
MAX_FRAMES = core.MAX_FRAMES
MAX_IMAGE_SIDE = 8000                    # reject absurd dimensions (decompression-bomb guard)
REPORT_RETENTION_DAYS = _int("DEEPLENS_REPORT_RETENTION_DAYS", 30)
JOB_TTL_SECONDS = 3600
UPLOAD_TMP_DIR = Path(os.environ.get("DEEPLENS_TMP", "")) if os.environ.get("DEEPLENS_TMP") else Path(__import__("tempfile").gettempdir()) / "deeplens_uploads"
FRONTEND_DIR = core.FRONTEND_DIR
MAX_CONTENT_LENGTH = int(MAX_VIDEO_MB * 1024 * 1024 * 1.02) + 1024 * 64
APP_VERSION = "2.0.0"
