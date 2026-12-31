"""Read-only access to MLflow experiment data and saved evaluation files."""
from __future__ import annotations
import json
import pandas as pd
import config

try:  # MLflow is optional for inference: the website must keep working without it
    import mlflow
except Exception:  # pragma: no cover
    mlflow = None


def available() -> bool:
    return mlflow is not None

def setup() -> str:
    """Point MLflow at the persistent SQLite store and ensure the experiment exists."""
    if mlflow is None:
        raise RuntimeError("MLflow is not installed (pip install mlflow).")
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        config.MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        eid = mlflow.create_experiment(config.EXPERIMENT_NAME, artifact_location=config.MLRUNS_DIR.as_uri())
        from mlflow.tracking import MlflowClient
        MlflowClient().set_experiment_tag(eid, "mlflow.note.content", config.EXPERIMENT_DESCRIPTION)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return config.EXPERIMENT_NAME

def runs_df() -> pd.DataFrame:
    if mlflow is None:
        return pd.DataFrame()
    mlflow.set_tracking_uri(config.TRACKING_URI)
    if not config.MLFLOW_DB.exists():
        return pd.DataFrame()
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        return pd.DataFrame()
    return mlflow.search_runs([exp.experiment_id], order_by=["metrics.best_val_f1 DESC"])

def load_evaluation(run_id: str) -> dict | None:
    f = config.REPORTS_DIR / run_id / "evaluation.json"
    return json.loads(f.read_text()) if f.exists() else None

def best_evaluation() -> dict | None:
    f = config.MODELS_DIR / "best_info.json"
    if not f.exists(): return None
    info = json.loads(f.read_text()); ev = load_evaluation(info["run_id"])
    return {"info": info, "eval": ev, "dir": config.REPORTS_DIR / info["run_id"]}


def metric_history(run_id: str, key: str) -> list[tuple[int, float]]:
    """Per-epoch values of one metric for one run (empty if the run or metric does not exist)."""
    if mlflow is None:
        return []
    from mlflow.tracking import MlflowClient
    try:
        mlflow.set_tracking_uri(config.TRACKING_URI)
        return [(m.step, m.value) for m in sorted(MlflowClient().get_metric_history(run_id, key), key=lambda m: m.step)]
    except Exception:
        return []


def list_artifacts(run_id: str, path: str | None = None) -> list[dict]:
    """Artifact files of a run as [{path, is_dir, size}] (empty if the store is unavailable)."""
    if mlflow is None:
        return []
    from mlflow.tracking import MlflowClient
    try:
        mlflow.set_tracking_uri(config.TRACKING_URI)
        return [{"path": a.path, "is_dir": a.is_dir, "size": a.file_size} for a in MlflowClient().list_artifacts(run_id, path)]
    except Exception:
        return []


def evaluated_runs() -> list[dict]:
    """Runs that have an evaluation.json report on disk, newest first (for the Performance page)."""
    out = []
    if config.REPORTS_DIR.exists():
        for d in config.REPORTS_DIR.iterdir():
            f = d / "evaluation.json"
            if f.exists():
                try:
                    ev = json.loads(f.read_text()); out.append({"run_id": d.name, "dir": d, "eval": ev, "mtime": f.stat().st_mtime})
                except (json.JSONDecodeError, OSError):
                    continue
    return sorted(out, key=lambda r: -r["mtime"])
