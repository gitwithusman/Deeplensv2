from flask import jsonify


def ok(data=None, status: int = 200, **extra):
    body = {"ok": True, "data": data}
    body.update(extra)
    return jsonify(body), status


def fail(code: str, message: str, status: int = 400):
    return jsonify({"ok": False, "error": {"code": code, "message": message}}), status
