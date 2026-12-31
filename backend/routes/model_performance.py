from flask import Blueprint, request
from backend.services import model_service, performance_service, dataset_service
from backend.utils.responses import ok

bp = Blueprint("model", __name__)


@bp.get("/api/model/status")
def model_status():
    return ok(model_service.status())


@bp.get("/api/model/metrics")
def model_metrics():
    return ok(performance_service.metrics(request.args.get("run_id")))


@bp.get("/api/dataset/status")
def dataset_status():
    return ok(dataset_service.inspect(deep=request.args.get("deep") == "1", use_cache=request.args.get("refresh") != "1"))
