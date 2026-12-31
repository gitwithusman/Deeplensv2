import platform, sys, time
from flask import Blueprint
import config as core
from backend import config as cfg
from backend.services import model_service, mlflow_service, dataset_service
from backend.utils.responses import ok

bp = Blueprint("health", __name__)
_started = time.time()


@bp.get("/api/health")
def health():
    ms, ml = model_service.status(), mlflow_service.status()
    ds = dataset_service.inspect(deep=False)
    return ok({"status": "ok", "app": "DeepLens", "version": cfg.APP_VERSION, "uptime_s": round(time.time() - _started),
               "python": platform.python_version(), "torch": ms.get("torch"), "device": ms.get("device"),
               "components": {"model": {"ready": ms["ready"], "message": ms["message"]},
                              "mlflow": {"installed": ml["mlflow_installed"], "runs": ml["run_count"], "ui_reachable": ml["ui_reachable"], "message": ml["message"]},
                              "dataset": {"state": ds["state"], "data_kind": ds["data_kind"], "populated": ds["populated"]}}})
