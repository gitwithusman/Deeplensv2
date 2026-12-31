"""Torch-free helpers shared by the web backend."""
from __future__ import annotations
import json
import config


class ModelNotFoundError(FileNotFoundError):
    pass


def best_info() -> dict | None:
    f = config.MODELS_DIR / "best_info.json"
    return json.loads(f.read_text()) if f.exists() else None


def model_config() -> dict | None:
    f = config.MODELS_DIR / "model_config.json"
    return json.loads(f.read_text()) if f.exists() else None
