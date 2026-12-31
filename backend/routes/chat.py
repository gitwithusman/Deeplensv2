"""Chatbot API. POST /api/chat accepts multipart/form-data (message, session_id, file) or JSON (message, session_id)."""
from flask import Blueprint, request
from backend.services import chat_service, model_service
from backend.utils.responses import ok
from backend.utils.validators import ApiError

bp = Blueprint("chat", __name__)


@bp.post("/api/chat")
def chat():
    if request.files:
        f = request.files.get("file")
        data = f.read() if f is not None and f.filename else None
        name = f.filename if data is not None else None
        form = request.form
    else:
        j = request.get_json(silent=True) or {}
        if not isinstance(j, dict):
            raise ApiError("bad_request", "Send a JSON object or multipart form data.", 400)
        data, name, form = None, None, j
    msg = form.get("message", "")
    if not isinstance(msg, str):
        raise ApiError("bad_request", "'message' must be text.", 400)
    sid = form.get("session_id")
    return ok(chat_service.respond(msg, data, name, sid if isinstance(sid, str) else None))


@bp.get("/api/chat/status")
def chat_status():
    st = model_service.status(); s = chat_service.llm_settings()
    return ok({"assistant_mode": "llm" if s["key"] else "rule_based", "llm_configured": bool(s["key"]), "llm_model": s["model"] if s["key"] else None,
               "model_ready": bool(st.get("ready")), "model_message": st.get("message"), "architecture": st.get("architecture"), "warning": st.get("warning")})


@bp.delete("/api/chat/session/<sid>")
def chat_forget(sid):
    return ok({"cleared": chat_service.forget(sid)})
