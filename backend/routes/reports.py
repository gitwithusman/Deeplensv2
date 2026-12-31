import json
from flask import Blueprint, Response, request
from backend.services import report_service
from backend.utils.responses import ok

bp = Blueprint("reports", __name__)


@bp.get("/api/reports/<report_id>")
def get_report(report_id):
    fmt = request.args.get("format", "json").lower()
    if fmt == "txt":
        body, mime, ext = report_service.as_text(report_id), "text/plain; charset=utf-8", "txt"
    elif fmt == "pdf":
        body, mime, ext = report_service.as_pdf(report_id), "application/pdf", "pdf"
    else:                                                       # the small PDF preview image is not part of the JSON view
        body, mime, ext = json.dumps({k: v for k, v in report_service.load(report_id).items() if k != "preview"}, indent=2), "application/json", "json"
    headers = {"Content-Disposition": f'attachment; filename="deeplens_report_{report_id[:8]}.{ext}"'} if request.args.get("download") else {}
    return Response(body, mimetype=mime.split(";")[0], headers=headers)
