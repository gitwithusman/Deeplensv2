from flask import Blueprint, request
from backend.services import mlflow_service
from backend.utils.responses import ok

bp = Blueprint("experiments", __name__)


@bp.get("/api/mlflow/status")
def status():
    return ok(mlflow_service.status())


@bp.get("/api/mlflow/experiments")
def experiments():
    st = mlflow_service.status()
    return ok({"experiments": [{"name": st["experiment"], "run_count": st["run_count"], "found": st["experiment_found"]}], "status": st})


@bp.get("/api/mlflow/runs")
def runs():
    return ok({"runs": mlflow_service.runs(), "status": mlflow_service.status()})


@bp.get("/api/mlflow/compare")
def compare():
    return ok(mlflow_service.compare())


@bp.get("/api/mlflow/runs/<run_id>/history")
def run_history(run_id):
    return ok({"run_id": run_id, "metric": request.args.get("metric", "val_loss"), "points": mlflow_service.history(run_id, request.args.get("metric", "val_loss"))})


@bp.get("/api/experiments/report")
def tuning_report():
    """The report written by scripts/tune.py (executed experiments, selection rule, hyper-parameter effects)."""
    import json
    import config as core
    from backend.utils.validators import ApiError
    f = core.TUNING_DIR / "tuning_report.json"
    if not f.exists():
        raise ApiError("no_report", "No tuning report yet. Run: python scripts/tune.py", 404)
    return ok(json.loads(f.read_text()))
