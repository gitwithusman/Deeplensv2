from flask import Blueprint
from deeplens import history
from backend.services import dashboard_service
from backend.utils.responses import ok

bp = Blueprint("dashboard", __name__)


@bp.get("/api/dashboard")
def dashboard():
    return ok(dashboard_service.data())


@bp.delete("/api/dashboard/history")
def clear_history():
    history.clear()
    return ok({"cleared": True})
