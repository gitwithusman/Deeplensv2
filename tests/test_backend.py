"""API / website integration tests against an isolated workspace with a really trained (smoke-test) model and real MLflow runs."""
import io, json, os, re, time
from pathlib import Path
import cv2, numpy as np, pytest
import config

PAGES = ["", "about", "detector", "technology", "dashboard", "model-performance", "dataset", "experiments", "audio-detector", "faq", "documentation", "contact", "privacy-policy", "terms", "video-scanner"]


@pytest.fixture(scope="module")
def env(trained, tmp_path_factory):
    from backend import config as cfg
    from backend.app import create_app
    from backend.services import model_service, dataset_service
    old = cfg.UPLOAD_TMP_DIR; cfg.UPLOAD_TMP_DIR = tmp_path_factory.mktemp("uploads")
    model_service.reset(); dataset_service._cache.update(t=0, val=None)
    app = create_app(); app.config["TESTING"] = True
    yield {"c": app.test_client(), "cfg": cfg, "trained": trained}
    cfg.UPLOAD_TMP_DIR = old


J = lambda r: r.get_json()
def smoke_png(label="FAKE", i=0): return sorted((config.DATA_RAW / label).glob("*.png"))[i].read_bytes()
def post_img(c, data, name="x.png", **kw): return c.post("/api/analyze/image", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data", **kw)
def make_video(path, n=40):
    frames = [cv2.resize(cv2.imread(str(p)), (128, 128)) for p in sorted((config.DATA_RAW / "FAKE").glob("*.png"))[:8]]
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 128))
    for i in range(n): w.write(frames[i % len(frames)])
    w.release(); return path
def wait(c, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = J(c.get(f"/api/jobs/{jid}"))["data"]
        if j["status"] in ("done", "error"): return j
        time.sleep(0.3)
    raise AssertionError("job timeout")


# ---------------- site ----------------
def test_health(env):
    r = env["c"].get("/api/health"); d = J(r)["data"]
    assert r.status_code == 200 and d["status"] == "ok" and d["components"]["model"]["ready"] and d["components"]["dataset"]["populated"]
    assert str(config.HOME) not in r.get_data(as_text=True), "internal paths must never leak"


@pytest.mark.parametrize("page", PAGES)
def test_pages_served(env, page):
    r = env["c"].get("/" + page); html = r.get_data(as_text=True)
    assert r.status_code == 200 and "text/html" in r.content_type and 'id="site-header"' in html and 'id="site-footer"' in html
    assert page == "documentation" or "streamlit" not in html.lower()


def test_aliases_and_404(env):
    c = env["c"]; assert c.get("/image-scanner").status_code == 200 and c.get("/features").status_code == 200
    r = c.get("/nope"); assert r.status_code == 404 and "Page not found" in r.get_data(as_text=True)
    r = c.get("/api/nope"); assert r.status_code == 404 and J(r)["ok"] is False
    assert c.get("/assets/%2e%2e/%2e%2e/config.py").status_code == 404 and b"HOME" not in c.get("/css/../config.py").data


def test_every_local_reference_and_link_resolves(env):
    c = env["c"]; seen = 0
    sources = {p: c.get("/" + p).get_data(as_text=True) for p in PAGES}; sources["main.js"] = (config.FRONTEND_DIR / "js" / "main.js").read_text()
    for name, html in sources.items():
        for ref in re.findall(r'(?:src|href)="(/(?:css|js|vendor|assets)/[^"]+)"', html):
            assert c.get(ref).status_code == 200, f"{name}: broken reference {ref}"; seen += 1
        for link in set(re.findall(r'href="(/[a-z\-]*)(?:#[a-z]+)?"', html)):
            assert c.get(link).status_code == 200, f"{name}: broken link {link}"; seen += 1
    assert seen > 100


def test_security_headers_and_no_inline_or_external(env):
    h = env["c"].get("/").headers; assert "default-src 'self'" in h["Content-Security-Policy"] and h["X-Content-Type-Options"] == "nosniff" and env["c"].get("/api/health").headers["Cache-Control"] == "no-store"
    for f in config.FRONTEND_DIR.glob("*.html"):
        t = f.read_text(encoding="utf-8")
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>\s*\S", t), f"inline script in {f.name}"
        assert not re.search(r'(?:src|href)="https?://', t), f"external resource in {f.name}"


def test_typography_is_self_hosted_inter_and_manrope_on_a_light_theme():
    css = "".join(p.read_text() for p in (config.FRONTEND_DIR / "css").glob("*.css"))
    assert '--font:"Inter"' in css and '--font-head:"Manrope"' in css and "@font-face" in css
    assert "color-scheme:light" in css and "color-scheme:dark" not in css
    assert "Times New Roman" not in css and "fonts.googleapis" not in css and "fonts.gstatic" not in css          # no external font requests
    for f in ("inter-latin-wght-normal.woff2", "manrope-latin-wght-normal.woff2"):
        assert (config.FRONTEND_DIR / "assets" / "fonts" / f).stat().st_size > 10_000
    charts = (config.FRONTEND_DIR / "js" / "charts.js").read_text()
    assert '"Inter"' in charts and "Times New Roman" not in charts


def test_no_streamlit_dependency():
    for folder in ("backend", "deeplens", "scripts"):
        for f in (config.ROOT / folder).rglob("*.py"):
            assert not re.search(r"^\s*(import|from)\s+streamlit", f.read_text(encoding="utf-8"), re.M), f
    assert "streamlit" not in (config.ROOT / "requirements.txt").read_text().lower()


# ---------------- model + image ----------------
def test_model_status(env):
    d = J(env["c"].get("/api/model/status"))["data"]
    assert d["ready"] and d["classes"] == ["REAL", "FAKE"] and d["architecture"] in config.ARCHS and d["data_kind"] == "smoke_test" and "SYNTHETIC" in d["warning"] and d["registry_champion"]["run_id"] == d["run_id"]


def test_image_analysis_end_to_end(env):
    c = env["c"]; r = post_img(c, smoke_png()); x = J(r)["data"]; assert r.status_code == 200, J(r)
    assert x["prediction"] in ("REAL", "FAKE") and abs(x["real_probability"] + x["fake_probability"] - 1) < 1e-3 and (x["prediction"] == "FAKE") == (x["fake_probability"] >= .5)
    assert x["preprocessing"]["mode"] == "whole_image" and x["model"]["architecture"] in config.ARCHS and x["model"]["source"].startswith("mlflow registry") and x["processing_seconds"] >= 0
    for k in ("original", "model_input", "face", "heatmap", "overlay"): assert x["images"][k].startswith("data:image/png;base64,")
    assert not post_img(c, smoke_png(), "a.png", query_string={}).status_code != 200
    rep = c.get(f"/api/reports/{x['report_id']}?format=json&download=1"); body = json.loads(rep.get_data(as_text=True))
    assert "attachment" in rep.headers["Content-Disposition"] and body["prediction"] == x["prediction"] and "images" not in body and body["disclaimer"]
    assert "DeepLens analysis report" in c.get(f"/api/reports/{x['report_id']}?format=txt").get_data(as_text=True)
    g = J(c.post("/api/gradcam", data={"file": (io.BytesIO(smoke_png()), "g.png")}, content_type="multipart/form-data"))["data"]; assert set(g["images"]) == {"face", "heatmap", "overlay"}


def test_same_image_same_prediction_and_model_loaded_once(env):
    c = env["c"]; a, b = J(post_img(c, smoke_png()))["data"], J(post_img(c, smoke_png()))["data"]
    assert a["fake_probability"] == b["fake_probability"]
    from backend.services import model_service; d1 = model_service.get_detector(); assert d1 is model_service.get_detector()


def test_image_validation_errors(env):
    c = env["c"]; code = lambda r: J(r)["error"]["code"]
    assert post_img(c, b"GIF89a....", "a.gif").status_code == 415
    assert post_img(c, b"this is not an image", "a.png").status_code == 415 and code(post_img(c, b"", "a.png")) == "empty_file"
    assert code(post_img(c, smoke_png()[:60], "trunc.png")) in ("invalid_image",) and post_img(c, smoke_png()[:60], "trunc.png").status_code == 422
    assert c.post("/api/analyze/image").status_code == 400
    ok, tiny = cv2.imencode(".png", np.zeros((16, 16, 3), np.uint8)); assert code(post_img(c, tiny.tobytes(), "tiny.png")) == "image_too_small"
    old = env["cfg"].MAX_IMAGE_MB; env["cfg"].MAX_IMAGE_MB = 0
    try: assert post_img(c, smoke_png()).status_code == 413
    finally: env["cfg"].MAX_IMAGE_MB = old


def test_video_job(env, tmp_path):
    c = env["c"]; v = make_video(tmp_path / "v.mp4")
    r = c.post("/api/analyze/video", data={"file": (open(v, "rb"), "v.mp4"), "every_n_seconds": "1", "max_frames": "10"}, content_type="multipart/form-data"); assert r.status_code == 202, J(r)
    j = wait(c, J(r)["data"]["job_id"]); assert j["status"] == "done", j; x = j["result"]
    assert x["video_prediction"] in ("REAL", "FAKE") and x["frames_analysed"] >= 1 and abs(x["mean_fake_probability"] - np.mean([f["fake_prob"] for f in x["frames"] if f["face"]])) < 1e-3
    assert not list(env["cfg"].UPLOAD_TMP_DIR.glob("*")), "temporary upload must be deleted" and c.get(f"/api/reports/{x['report_id']}?format=txt").status_code == 200


def test_video_validation(env):
    c = env["c"]; fake = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
    post = lambda data, name: c.post("/api/analyze/video", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")
    assert post(b"x" * 100, "a.mp4").status_code == 415 and post(b"x" * 100, "a.mkv").status_code == 415
    r = post(fake, "a.mp4"); assert r.status_code == 422 and J(r)["error"]["code"] == "invalid_video" and c.get("/api/jobs/nope").status_code == 404 and not list(env["cfg"].UPLOAD_TMP_DIR.glob("*"))


# ---------------- dashboard / metrics / mlflow / dataset ----------------
def test_dashboard_numbers_are_real(env):
    d = J(env["c"].get("/api/dashboard"))["data"]
    assert d["dataset"]["total"] == 120 and d["dataset"]["real"] == 60 and d["dataset"]["fake"] == 60 and d["dataset"]["data_kind"] == "smoke_test" and d["experiments"]["count"] == 3
    assert d["experiments"]["best_val_f1"] == pytest.approx(max(r["val_f1"] for r in env["trained"]["report"]["runs"])) and d["experiments"]["latest"]["name"].startswith("t-") and d["model"]["ready"]
    assert d["summary"]["images"] >= 3 and len(d["recent"]) == d["summary"]["total"]


def test_model_metrics_validation_vs_test(env):
    d = J(env["c"].get("/api/model/metrics"))["data"]; s = d["selected"]; assert len(d["runs"]) == 3 and s["deployed"]
    assert s["validation"]["n"] == sum(sum(r) for r in s["validation"]["confusion_matrix"]["matrix"]) and "validation" in s["validation"]["split"]
    assert s["test"] and "TEST" in s["test"]["split"] and s["test"]["n"] == sum(sum(r) for r in s["test"]["confusion_matrix"]["matrix"]) and len(s["history"]) >= 1
    other = next(r for r in d["runs"] if not r["deployed"]); o = J(env["c"].get(f"/api/model/metrics?run_id={other['run_id']}"))["data"]["selected"]
    assert o["test"] is None and o["validation"]["metrics"], "non-selected runs have validation metrics only"
    assert env["c"].get("/api/model/metrics?run_id=bogus").status_code == 404


def test_mlflow_and_tuning_endpoints(env):
    c = env["c"]; st = J(c.get("/api/mlflow/status"))["data"]
    assert st["run_count"] == 3 and st["experiment"] == config.EXPERIMENT_NAME and st["champion"] and st["ui_reachable"] is False
    runs = J(c.get("/api/mlflow/runs"))["data"]["runs"]; assert len(runs) == 3 and sum(r["deployed"] for r in runs) == 1 and {"arch", "lr", "batch_size", "optimizer"} <= set(runs[0]["params"]) and "best_val_f1" in runs[0]["metrics"]
    cmp_ = J(c.get("/api/mlflow/compare"))["data"]; assert len(cmp_["table"]) == 3 and cmp_["best_run_id"] == env["trained"]["report"]["best_run_id"] and len(cmp_["curves"]["val_loss"]) == 3
    assert J(c.get(f"/api/mlflow/runs/{runs[0]['run_id']}/history?metric=val_loss"))["data"]["points"]
    rep = J(c.get("/api/experiments/report"))["data"]; assert rep["n_experiments"] == 3 and rep["test_set_used_for_selection"] is False and rep["hyperparameter_effects"]


def test_dataset_status_real_counts(env):
    d = J(env["c"].get("/api/dataset/status?refresh=1"))["data"]
    assert d["populated"] and d["totals"] == {"real": 60, "fake": 60, "files": 120} and sum(sum(p.values()) for p in d["splits"].values()) == 120 and d["state"] == "smoke_test" and d["stats"]["rejected"]["total"] == 0
    deep = J(env["c"].get("/api/dataset/status?deep=1&refresh=1"))["data"]["deep"]; assert deep["checked"] == 120 and deep["corrupted_count"] == 0 and deep["dataloader_ok"] and deep["preprocessing_ok"]
    assert any(c["name"] == "Leakage between splits" and c["status"] == "ok" for c in J(env["c"].get("/api/dataset/status"))["data"]["checks"])


def test_missing_and_empty_dataset_are_reported_honestly(env, tmp_path, monkeypatch):
    from backend.services import dataset_service
    monkeypatch.setattr(config, "DATA_RAW", tmp_path / "none"); monkeypatch.setattr(config, "SPLIT_CSV", tmp_path / "none.csv"); monkeypatch.setattr(config, "DATA_PROCESSED", tmp_path / "none-p")
    d = dataset_service.inspect(False, False); names = {c["name"]: c for c in d["checks"]}
    assert d["state"] == "missing" and not d["populated"] and "data/raw/REAL" in names["REAL folder"]["detail"] and "prepare_dataset" in names["splits.csv"]["detail"] and d["totals"]["files"] == 0
    (tmp_path / "e" / "REAL").mkdir(parents=True); (tmp_path / "e" / "FAKE").mkdir(parents=True); monkeypatch.setattr(config, "DATA_RAW", tmp_path / "e")
    d = dataset_service.inspect(False, False); assert not d["populated"] and "empty folder is not a dataset" in {c["name"]: c for c in d["checks"]}["REAL images"]["detail"]


# ---------------- audio (locked) ----------------
def test_audio_detector_is_locked(env):
    c = env["c"]; assert J(c.get("/api/audio/status"))["data"]["available"] is False
    r = c.post("/api/audio/analyze", data={"file": (io.BytesIO(b"RIFF"), "a.wav")}, content_type="multipart/form-data"); assert r.status_code == 501 and J(r)["error"]["code"] == "feature_locked" and "prediction" not in r.get_data(as_text=True)
    html = c.get("/audio-detector").get_data(as_text=True); assert "Coming soon" in html and "disabled" in html and 'type="file"' not in html and "microphone.svg" in html
    assert "audio" not in (config.ROOT / "backend" / "services" / "image_service.py").read_text().lower()


# ---------------- reports, safety, resilience ----------------
def test_reports_errors_and_retention(env):
    c = env["c"]; assert c.get("/api/reports/not-a-valid-id").status_code == 400 and J(c.get("/api/reports/" + "a" * 32))["error"]["code"] == "report_not_found"
    from backend.services import report_service
    rid = report_service.save({"x": 1}); f = config.GENERATED_DIR / f"{rid}.json"; os.utime(f, (1, 1)); assert report_service.cleanup(30) >= 1 and not f.exists()


def test_filename_sanitising():
    from backend.utils.validators import safe_filename
    assert safe_filename("../../etc/passwd") == "passwd" and not set(safe_filename("<script>alert(1)</script>.jpg")) & set("<>/\\") and safe_filename(None) == "upload" and len(safe_filename("a" * 500)) <= 100


def test_model_not_ready_is_explicit_and_site_keeps_working(env, tmp_path, monkeypatch):
    from backend.services import model_service
    monkeypatch.setattr(config, "BEST_CKPT", tmp_path / "missing.pt"); monkeypatch.setattr(config, "MLFLOW_DB", tmp_path / "missing.db"); model_service.reset()
    c = env["c"]; r = post_img(c, smoke_png()); assert r.status_code == 503 and J(r)["error"]["code"] == "model_not_ready"
    assert J(c.get("/api/model/status"))["data"]["ready"] is False and c.get("/api/dashboard").status_code == 200 and c.get("/detector").status_code == 200
    monkeypatch.undo(); model_service.reset()


def test_works_without_mlflow_using_checkpoint(env, monkeypatch):
    from deeplens import tracking; from backend.services import model_service
    monkeypatch.setattr(tracking, "mlflow", None); model_service.reset(); c = env["c"]
    st = J(c.get("/api/mlflow/status"))["data"]; assert st["mlflow_installed"] is False and "not installed" in st["message"] and c.get("/api/dashboard").status_code == 200
    x = J(post_img(c, smoke_png()))["data"]; assert x["model"]["source"].startswith("local checkpoint")           # fallback keeps predictions working
    monkeypatch.undo(); model_service.reset()
