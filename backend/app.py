"""DeepLens web application: serves the standalone HTML/CSS/JS frontend and the JSON API."""
from __future__ import annotations
import logging, time, sys
from logging.handlers import RotatingFileHandler
from flask import Flask, request, send_from_directory
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
import config as core
from backend import config as cfg
from backend.utils.validators import ApiError
from backend.utils.responses import fail

PAGES = {"": "index.html", "about": "about.html", "detector": "detector.html", "image-scanner": "detector.html", "technology": "technology.html",
         "features": "technology.html", "video-scanner": "video-scanner.html", "dashboard": "dashboard.html", "model-performance": "model-performance.html", "dataset": "dataset.html",
         "experiments": "experiments.html", "audio-detector": "audio-detector.html", "faq": "faq.html", "documentation": "documentation.html", "contact": "contact.html",
         "privacy-policy": "privacy-policy.html", "terms": "terms.html"}


def _logging() -> None:
    core.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger("deeplens"); root.setLevel(logging.INFO)
    if not root.handlers:
        fh = RotatingFileHandler(core.LOG_DIR / "deeplens.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"); fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); root.addHandler(fh); root.addHandler(sh)


def create_app() -> Flask:
    _logging(); log = logging.getLogger("deeplens.app")
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = cfg.MAX_CONTENT_LENGTH
    app.config["JSON_SORT_KEYS"] = False

    from backend.routes import health, dashboard, model_performance, image_detection, video_detection, experiments, reports, audio, chat
    for m in (health, dashboard, model_performance, image_detection, video_detection, experiments, reports, audio, chat):
        app.register_blueprint(m.bp)
    from backend.services import report_service
    try:
        removed = report_service.cleanup()
        if removed:
            log.info("Removed %d expired generated report(s)", removed)
    except Exception:
        log.exception("report cleanup failed")

    import collections, threading
    _hits: dict[str, collections.deque] = {}; _hits_lock = threading.Lock()

    @app.before_request
    def rate_limit():
        """Sliding one-minute window per client address on the expensive POST endpoints (analysis and chat). 0 disables it."""
        if not core.RATE_LIMIT_PER_MIN or request.method != "POST" or not request.path.startswith(("/api/analyze", "/api/chat", "/api/gradcam")):
            return None
        now = time.monotonic(); ip = request.remote_addr or "?"
        with _hits_lock:
            q = _hits.setdefault(ip, collections.deque())
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= core.RATE_LIMIT_PER_MIN:
                raise ApiError("rate_limited", f"Too many requests: limit is {core.RATE_LIMIT_PER_MIN} analyses per minute. Please wait a moment.", 429)
            q.append(now)
            if len(_hits) > 5000:                                   # bound memory: drop idle clients
                for k in [k for k, v in _hits.items() if not v or now - v[-1] > 60]:
                    _hits.pop(k, None)
        return None

    @app.after_request
    def headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                                                   "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.errorhandler(ApiError)
    def api_error(e: ApiError):
        if e.status >= 500:
            log.warning("API error %s: %s", e.code, e.message)
        return fail(e.code, e.message, e.status)

    @app.errorhandler(RequestEntityTooLarge)
    def too_big(e):
        return fail("file_too_large", f"Upload exceeds the size limit (images {cfg.MAX_IMAGE_MB} MB, videos {cfg.MAX_VIDEO_MB} MB).", 413)

    @app.errorhandler(HTTPException)
    def http_error(e: HTTPException):
        if request.path.startswith("/api/"):
            return fail(e.name.lower().replace(" ", "_"), e.description or e.name, e.code or 500)
        if e.code == 404:
            return send_from_directory(cfg.FRONTEND_DIR, "404.html"), 404
        return e

    @app.errorhandler(Exception)
    def unhandled(e: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.path)
        if request.path.startswith("/api/"):
            return fail("internal_error", "An unexpected server error occurred. Details were written to logs/deeplens.log.", 500)
        return "Internal server error", 500

    # ---- frontend (separate HTML / CSS / JS files) ----
    @app.get("/", defaults={"page": ""})
    @app.get("/<page>")
    def site(page: str):
        key = page[:-5] if page.endswith(".html") else page
        if key == "how-it-works":                       # replaced by the About Us presentation (kept so old links keep working)
            from flask import redirect
            return redirect("/about", code=301)
        if key in PAGES:
            return send_from_directory(cfg.FRONTEND_DIR, PAGES[key])
        if key in ("favicon.ico",):
            return send_from_directory(cfg.FRONTEND_DIR / "assets" / "logos", "logo.svg", mimetype="image/svg+xml")
        return http_404()

    def http_404():
        if request.path.startswith("/api/"):
            return fail("not_found", "Unknown API endpoint.", 404)
        return send_from_directory(cfg.FRONTEND_DIR, "404.html"), 404

    @app.get("/<path:asset>")
    def assets(asset: str):
        if asset.split("/")[0] not in ("css", "js", "assets", "vendor"):
            return http_404()
        resp = send_from_directory(cfg.FRONTEND_DIR, asset)
        resp.headers["Cache-Control"] = "no-cache" if cfg.DEBUG else "public, max-age=3600"
        return resp

    log.info("DeepLens %s ready (frontend: %s)", cfg.APP_VERSION, cfg.FRONTEND_DIR.name)
    return app
