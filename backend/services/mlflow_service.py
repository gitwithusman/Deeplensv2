"""Read-only MLflow access. The website stays fully usable when MLflow (or its UI server) is unavailable."""
from __future__ import annotations
import math, urllib.request
import config as core
from backend import config as cfg
from deeplens import tracking
from deeplens.info import best_info

SCALARS = ("best_val_f1", "best_val_loss", "learning_rate", "epoch_time_s", "val_f1", "val_accuracy", "val_precision", "val_recall", "val_roc_auc", "val_log_loss", "train_loss", "val_loss", "train_accuracy",
           "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_log_loss", "training_duration_s")


def _clean(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
    except TypeError:
        pass
    return v.item() if hasattr(v, "item") else v


def ui_reachable() -> bool:
    try:
        with urllib.request.urlopen(cfg.MLFLOW_UI_URL.rstrip("/") + "/health", timeout=0.8) as r:
            return r.status == 200
    except Exception:
        return False


def model_service_champion():
    from backend.services import model_service
    return model_service._champion()


def status() -> dict:
    df = tracking.runs_df()
    return {"mlflow_installed": tracking.available(), "store_present": core.MLFLOW_DB.exists(), "experiment": core.EXPERIMENT_NAME,
            "experiment_found": bool(len(df)) or False, "run_count": int(len(df)), "registered_model": core.REGISTERED_MODEL, "champion": model_service_champion(), "ui_url": cfg.MLFLOW_UI_URL, "ui_reachable": ui_reachable() if tracking.available() else False,
            "ui_command": "mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000",
            "message": ("MLflow is not installed (pip install mlflow)." if not tracking.available() else
                        "No MLflow store yet — train first (python scripts/tune.py)." if not core.MLFLOW_DB.exists() else
                        "No runs found in the experiment." if not len(df) else "OK")}


def runs() -> list[dict]:
    df = tracking.runs_df()
    if df.empty:
        return []
    best_id = (best_info() or {}).get("run_id")
    out = []
    for _, r in df.iterrows():
        params = {k[7:]: _clean(v) for k, v in r.items() if k.startswith("params.") and v == v}
        metrics = {k[8:]: _clean(float(v)) for k, v in r.items() if k.startswith("metrics.") and v == v}
        arts = [a["path"] for a in tracking.list_artifacts(r["run_id"])]
        out.append({"run_id": r["run_id"], "name": r.get("tags.mlflow.runName") or r["run_id"][:8], "status": r["status"],
                    "start_time": r["start_time"].isoformat() if hasattr(r["start_time"], "isoformat") else str(r["start_time"]),
                    "duration_s": metrics.get("training_duration_s"), "data_regime": _clean(r.get("tags.data_kind")), "selected_best": r.get("tags.selected_best") == "true",
                    "architecture": params.get("arch", "unknown"), "params": params, "metrics": metrics, "artifacts": arts,
                    "deployed": r["run_id"] == best_id})
    return out


def history(run_id: str, metric: str) -> list[dict]:
    if metric not in SCALARS and not metric.replace("_", "").isalnum():
        return []
    return [{"epoch": s + 1, "value": _clean(v)} for s, v in tracking.metric_history(run_id, metric)]


def compare(metrics: list[str] | None = None) -> dict:
    rs = runs()
    metrics = metrics or ["best_val_f1", "val_precision", "val_recall", "val_roc_auc", "best_val_loss", "training_duration_s"]
    table = [{"run_id": r["run_id"], "name": r["name"], "deployed": r["deployed"], **{m: r["metrics"].get(m) for m in metrics}} for r in rs]
    best = max((r for r in rs if r["metrics"].get("best_val_f1") is not None), key=lambda r: (r["metrics"]["best_val_f1"], -(r["metrics"].get("best_val_loss") or 9)), default=None)
    curves = {k: [{"run": r["name"], "points": history(r["run_id"], k)} for r in rs] for k in ("train_loss", "val_loss", "val_accuracy", "train_accuracy", "val_f1", "learning_rate")}
    return {"metrics": metrics, "table": table, "best_run": best["name"] if best else None, "best_run_id": best["run_id"] if best else None, "curves": curves}
