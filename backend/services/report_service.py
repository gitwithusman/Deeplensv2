"""Stores downloadable analysis reports (metadata plus a <=320 px preview used only for the PDF) and renders TXT / JSON / PDF views of the same record."""
from __future__ import annotations
import base64, io, json, re, time, uuid
from datetime import datetime
import config as core
from backend import config as cfg
from deeplens import reports as core_reports
from backend.utils.validators import ApiError

_ID = re.compile(r"^[a-f0-9]{32}$")


def save(report: dict) -> str:
    rid = uuid.uuid4().hex
    core.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    (core.GENERATED_DIR / f"{rid}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return rid


def load(rid: str) -> dict:
    if not _ID.match(rid or ""):
        raise ApiError("invalid_report_id", "Invalid report id.", 400)
    f = core.GENERATED_DIR / f"{rid}.json"
    if not f.exists():
        raise ApiError("report_not_found", "Report not found (it may have expired).", 404)
    return json.loads(f.read_text(encoding="utf-8"))


def as_text(rid: str) -> str:
    return core_reports.to_text(load(rid))


_COL = {"REAL": "#15803d", "FAKE": "#b91c1c", "UNCERTAIN": "#b45309"}
_LIMITS = ["Scores are outputs of a statistical model, not probabilities that an image is authentic or manipulated, and a REAL result does not confirm authenticity.",
           "The model was trained and validated on CIFAKE-style images (CIFAR-10 photographs versus Stable Diffusion images, 32 x 32 px). Other generators, much larger photographs, heavy compression or edits are outside the validated scope.",
           "DeepLens detects AI-generated images only. It does not detect face swaps, facial reenactment, editing, splicing or inpainting.",
           "Grad-CAM shows where the network looked; it is an explanation of model behaviour, not evidence of manipulation."]


def _img(uri: str | None, width_mm: float):
    from reportlab.lib.units import mm
    from reportlab.platypus import Image
    if not uri or "," not in uri:
        return None
    im = Image(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))); r = im.imageHeight / im.imageWidth; im.drawWidth = width_mm * mm; im.drawHeight = width_mm * mm * r
    return im


def as_pdf(rid: str) -> bytes:
    """Professional PDF for an analysis report (image or video). Every number comes from the stored inference result."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.graphics.shapes import Circle, Drawing, Line, String
    r = load(rid); is_video = r.get("type") == "video"; m = r.get("model") or {}
    label = r.get("video_prediction") if is_video else r.get("prediction"); col = colors.HexColor(_COL.get(label, "#334155"))
    ss = getSampleStyleSheet(); base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9, leading=12.5, textColor=colors.HexColor("#334155"))
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11.5, textColor=colors.HexColor("#111827"), spaceBefore=10, spaceAfter=4)
    small = ParagraphStyle("s", parent=base, fontSize=8, textColor=colors.HexColor("#64748b"))
    buf = io.BytesIO(); doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm, title="DeepLens analysis report", author="DeepLens")
    W = doc.width; story = []
    d = Drawing(W, 34)                                          # DeepLens mark: lens ring + neural nodes + scan line
    d.add(Circle(15, 17, 12, strokeColor=colors.HexColor("#4f6bff"), strokeWidth=2.6, fillColor=colors.HexColor("#eef2ff")))
    for (x1, y1, x2, y2) in ((9, 22, 15, 16), (15, 16, 22, 23), (10, 11, 15, 16), (15, 16, 21, 11)):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#7c3aed"), strokeWidth=0.9))
    for (x, y, rr) in ((15, 16, 2.4), (9, 22, 1.5), (22, 23, 1.5), (10, 11, 1.5), (21, 11, 1.5)):
        d.add(Circle(x, y, rr, fillColor=colors.HexColor("#4f46e5"), strokeColor=None))
    d.add(String(36, 12, "DeepLens", fontName="Helvetica-Bold", fontSize=17, fillColor=colors.HexColor("#111827")))
    d.add(String(W - 2, 14, "Image authenticity analysis report", fontName="Helvetica", fontSize=9, fillColor=colors.HexColor("#64748b"), textAnchor="end"))
    story += [d, Spacer(1, 4)]
    big = ParagraphStyle("v", parent=base, fontName="Helvetica-Bold", fontSize=22, textColor=colors.white, leading=26)
    t = Table([[Paragraph(label or "—", big), Paragraph("<b>Model estimate — not proof.</b><br/>" + (r.get("uncertainty") or "Scores are calibrated model outputs; they are not guaranteed accuracy or authenticity probabilities."), ParagraphStyle("vw", parent=base, textColor=colors.white))]],
              colWidths=[W * 0.32, W * 0.68]); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), col), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    story += [t, Spacer(1, 8)]
    dec = r.get("decision") or {}
    rows = [["REAL score", f"{r.get('real_probability', 0) * 100:.1f} %"], ["FAKE score", f"{r.get('fake_probability', 0) * 100:.1f} %"]]
    if r.get("raw_fake_probability") is not None:
        rows.append(["FAKE score before calibration", f"{r['raw_fake_probability'] * 100:.1f} %"])
    if dec:
        rows.append(["Decision policy", f"REAL if P(FAKE) ≤ {dec.get('t_real')}, FAKE if ≥ {dec.get('t_fake')}, otherwise UNCERTAIN (temperature {dec.get('temperature')})"])
    story += [Paragraph("Scores", h2), _kv(rows, W, base)]
    prev = r.get("preview") or {}
    a, b = _img(prev.get("original"), 70), _img(prev.get("overlay"), 70)
    if a is not None:
        cells = [[a, b or ""], [Paragraph("Uploaded image (preview)", small), Paragraph("Grad-CAM overlay (red = regions that most influenced the score)" if b else "Grad-CAM not available for this analysis", small)]]
        story += [Paragraph("Image and explanation", h2), Table(cells, colWidths=[W / 2, W / 2], style=[("VALIGN", (0, 0), (-1, -1), "TOP")])]
    img = r.get("image") or {}; pre = r.get("preprocessing") or {}; sc = r.get("scope") or {}
    det = [["File", r.get("filename", "—")], ["Detection category", "AI-generated image detection (whole image)"], ["Model architecture", m.get("architecture", "—")],
           ["Model version", f"{m.get('model_version', '—')} · run {str(m.get('run_id') or '—')[:8]}"], ["Preprocessing", f"{pre.get('mode', '—')} → {pre.get('model_input', '—')} px; " + ", ".join(pre.get("steps", []))],
           ["Processing time", f"{r.get('processing_seconds', '—')} s on {m.get('device', '—')}"], ["Analysis date", r.get("analysis_date", "—")]]
    if img:
        det.insert(1, ["Image", f"{img.get('width')} x {img.get('height')} px, {img.get('size_kb')} KB, {img.get('format')}"])
    if sc:
        det.append(["Faces detected", f"{sc.get('faces_detected', 0)} (scope: {sc.get('note', '')})"])
    if is_video:
        det += [["Frames analysed", str(r.get("frames_analysed", "—"))], ["Frames flagged FAKE", f"{(r.get('fake_frame_ratio') or 0) * 100:.0f} %"], ["Method", r.get("aggregation", "—")]]
    story += [Paragraph("Analysis details", h2), _kv(det, W, base)]
    from reportlab.platypus import KeepTogether
    story += [KeepTogether([Paragraph("Limitations", h2)] + [Paragraph("• " + x, base) for x in _LIMITS])]
    story += [Spacer(1, 10), Paragraph(f"Report {rid} · generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · DeepLens {m.get('model_version', '')}", small)]
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def _kv(rows, W, base):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    t = Table([[Paragraph(f"<b>{a}</b>", base), Paragraph(str(b).replace("&", "&amp;").replace("<", "&lt;"), base)] for a, b in rows], colWidths=[W * 0.28, W * 0.72])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def _footer(canvas, doc):
    from reportlab.lib import colors
    canvas.saveState(); canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.HexColor("#94a3b8"))
    canvas.drawString(doc.leftMargin, 9 * 2.835, "DeepLens · model outputs are estimates, not proof"); canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 9 * 2.835, f"Page {doc.page}"); canvas.restoreState()


def cleanup(days: int | None = None) -> int:
    """Delete generated reports older than the retention period. Returns the number removed."""
    days = cfg.REPORT_RETENTION_DAYS if days is None else days
    if days <= 0 or not core.GENERATED_DIR.exists():
        return 0
    cutoff, n = time.time() - days * 86400, 0
    for f in core.GENERATED_DIR.glob("*.json"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink(); n += 1
        except OSError:
            pass
    return n
