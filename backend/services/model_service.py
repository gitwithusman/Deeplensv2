"""Loads the champion model once (MLflow logged model, falling back to the local checkpoint) and serves it to the API."""
from __future__ import annotations
import logging, threading
import config as core
from deeplens.info import best_info, model_config
from deeplens import tracking
from deeplens.inference import SUPPORTED_TASKS, UNSUPPORTED_TASKS
from backend.utils.validators import ApiError

log = logging.getLogger("deeplens.model")
inference_lock = threading.RLock()     # kept for callers that need exclusive model access; Detector itself bounds concurrency and serialises Grad-CAM
_detector = None
_load_error: str | None = None
_load_lock = threading.Lock()


def _torch_info() -> dict:
    try:
        import torch
        return {"torch": torch.__version__, "device": str(core.DEVICE), "cuda": bool(torch.cuda.is_available())}
    except Exception as e:                      # pragma: no cover
        return {"torch": None, "device": None, "cuda": False, "torch_error": str(e)[:120]}


def _champion() -> dict | None:
    """Registry champion (cheap SQLite lookup); None if MLflow/registry unavailable."""
    if not tracking.available() or not core.MLFLOW_DB.exists():
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(core.TRACKING_URI)
        mv = MlflowClient().get_model_version_by_alias(core.REGISTERED_MODEL, core.CHAMPION_ALIAS)
        return {"version": mv.version, "run_id": mv.run_id}
    except Exception:
        return None


def status() -> dict:
    info, cfg = best_info() or {}, model_config() or {}
    ckpt, champ = core.BEST_CKPT.exists(), _champion()
    st = {"ready": False, "checkpoint_present": ckpt, "registry_champion": champ, "loaded": _detector is not None, "model_version": core.MODEL_VERSION,
          "architecture": cfg.get("arch") or info.get("arch"), "classes": core.CLASSES, "input_size": cfg.get("img_size"), "preprocess": cfg.get("preprocess"),
          "run_id": info.get("run_id"), "run_name": info.get("name"), "data_kind": info.get("data_kind") or cfg.get("data_kind"), "val_f1": info.get("val_f1"),
          "test_metrics": info.get("test"), "selection_rule": info.get("selection_rule"), "source": getattr(_detector, "source", None), **_torch_info(),
          "decision": cfg.get("decision"), "calibration": cfg.get("calibration"), "domain": cfg.get("domain"), "resize_mode": cfg.get("resize_mode"),
          "supported_tasks": list(SUPPORTED_TASKS), "unsupported_tasks": UNSUPPORTED_TASKS}
    if not (ckpt or champ):
        st["message"] = "No trained model found. Prepare the dataset and train: python scripts/prepare_dataset.py ; python scripts/tune.py"
        return st
    if _load_error:
        st["message"] = f"A trained model exists but could not be loaded: {_load_error}"
        return st
    st["ready"] = True; st["message"] = "Model ready."
    if st["data_kind"] == "smoke_test":
        st["warning"] = "This model was trained on SYNTHETIC smoke-test data. It only proves the pipeline runs; its predictions are meaningless."
    return st


def get_detector():
    """Lazy, cached load. Raises ApiError(model_not_ready) with a clear reason instead of ever faking a result."""
    global _detector, _load_error
    if _detector is not None:
        return _detector
    with _load_lock:
        if _detector is not None:
            return _detector
        try:
            from deeplens.inference import Detector
            _detector = Detector(); _load_error = None
            log.info("Model loaded from %s (%s, %s px, %s)", _detector.source, _detector.arch, _detector.size, core.DEVICE)
        except FileNotFoundError:
            raise ApiError("model_not_ready", "No trained model found. Run `python scripts/prepare_dataset.py` then `python scripts/tune.py`.", 503)
        except Exception as e:
            _load_error = f"{type(e).__name__}: {e}"[:200]
            log.exception("Model load failed")
            raise ApiError("model_load_failed", f"The trained model could not be loaded ({_load_error}).", 503)
    return _detector


def reset() -> None:
    """Drop the cached model (after retraining and in tests)."""
    global _detector, _load_error
    with _load_lock:
        if _detector is not None:
            try: _detector.cam.remove()
            except Exception: pass
        _detector = None; _load_error = None
