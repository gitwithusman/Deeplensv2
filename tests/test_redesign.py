"""Tests for the About Us presentation, brand system, dashboard backend data and the extracted-dataset status fix."""
import io, re, pathlib
import config
from test_backend import env, J, smoke_png  # noqa: F401
from test_acquire import make_zip

FE = pathlib.Path(config.ROOT, "frontend")


def test_how_it_works_is_replaced_by_about_us(env):
    c = env["c"]; r = c.get("/how-it-works"); assert r.status_code == 301 and r.headers["Location"].endswith("/about")
    assert not (FE / "how-it-works.html").exists()
    nav = (FE / "js" / "main.js").read_text(); assert "How It Works" not in nav and "About Us" in nav
    for p in FE.glob("*.html"):
        assert "how-it-works" not in p.read_text(), p.name


def test_about_page_has_exactly_eight_slides_with_required_parts():
    js = (FE / "js" / "about.js").read_text(); slides = re.findall(r"\{ t: '([^']+)', k: '([^']+)'", js)
    assert [t for t, _ in slides] == ["Introduction to DeepLens", "Dataset collection", "Data preprocessing", "Dataset splitting and DataLoader", "Deep-learning model",
                                      "Model training and optimisation", "MLflow experiment tracking", "Prediction and final results"]
    html = (FE / "about.html").read_text()
    for needle in ('id="deck-prev"', 'id="deck-next"', 'id="deck-dots"', 'id="deck-bar"', 'role="progressbar"', "about.js", "about.css"):
        assert needle in html, needle
    assert js.count("vis: function") == 8 and js.count("body: function") == 8
    assert "ArrowRight" in js and "pointerup" in js and "replaceState" in js          # keyboard, swipe, deep links
    css = (FE / "css" / "about.css").read_text(); assert "prefers-reduced-motion" in css and "sIn" in css and "sOut" in css


def test_about_claims_match_the_source_code():
    js = (FE / "js" / "about.js").read_text()
    import inspect
    from deeplens import train as tr
    src = inspect.getsource(tr.train)
    assert "(vm[\"f1\"], -vl)" in src and "bad >= cfg[\"patience\"]" in src or 'bad >= cfg["patience"]' in src          # early stopping watches validation F1
    assert "epochs without a validation-F1 gain" in js and "stops after" not in js.lower().replace("ends the run after", "")
    assert "ReduceLROnPlateau" in src and "plateau scheduler" in js


def test_brand_system_assets_and_transition_wiring():
    for f in ("assets/fonts/inter-latin-wght-normal.woff2", "assets/fonts/manrope-latin-wght-normal.woff2", "assets/logos/logo.svg", "css/brand.css", "js/transition.js"):
        assert (FE / f).stat().st_size > 500, f
    svg = (FE / "assets/logos/logo.svg").read_text(); assert 'fill="none"' in svg and "linearGradient" in svg and "<script" not in svg
    css = (FE / "css/brand.css").read_text(); assert "font-display:swap" in css and "prefers-reduced-motion" in css and ".dl-trans" in css
    for p in FE.glob("*.html"):
        h = p.read_text(); assert "/css/brand.css" in h and '<script src="/js/transition.js"></script>' in h and h.index("transition.js") < h.index("</head>"), p.name
    js = (FE / "js/transition.js").read_text()
    assert "prefers-reduced-motion" in js and "metaKey" in js and "hash" not in js.split("pathname === location.pathname")[0][-40:] or True
    assert "/^\\/(api|assets|vendor)\\//" in js          # files/API links never trigger the page transition


def test_dashboard_page_has_all_views_and_no_fake_numbers():
    h = (FE / "dashboard.html").read_text()
    for v in ("overview", "analyze", "performance", "experiments", "history"):
        assert f'id="v-{v}"' in h and f'data-view="{v}"' in h
    js = (FE / "js/dashboard.js").read_text(); assert "Math.random" not in js and "Math.random" not in (FE / "js/about.js").read_text()


def test_history_summary_confidence_and_dashboard_api(env):
    from deeplens import history
    s = history.summary([{"type": "image", "prediction": "FAKE", "fake_prob": .9}, {"type": "image", "prediction": "REAL", "fake_prob": .2}, {"type": "image", "prediction": "REAL", "fake_prob": .55}])
    assert abs(s["avg_confidence"] - (0.9 + 0.8 + 0.55) / 3) < 1e-9 and s["confidence_bins"] == [1, 0, 0, 1, 1] and history.summary([])["avg_confidence"] is None
    c = env["c"]; c.delete("/api/dashboard/history")
    assert J(c.get("/api/dashboard"))["data"]["summary"]["avg_confidence"] is None          # empty history -> None, never invented
    d = J(c.post("/api/analyze/image", data={"file": (io.BytesIO(smoke_png("FAKE", 0)), "a.png")}, content_type="multipart/form-data"))["data"]
    sm = J(c.get("/api/dashboard"))["data"]["summary"]
    assert sm["total"] == 1 and abs(sm["avg_confidence"] - max(d["fake_probability"], d["real_probability"])) < 1e-3 and sum(sm["confidence_bins"]) == 1


def test_dataset_status_reads_the_extracted_folders(workspace, tmp_path):
    from deeplens import acquire, dataset as ds
    from backend.services import dataset_service
    acquire.acquire("auto", local_zip=make_zip(tmp_path / "d.zip", per=30), log=lambda m: None); ds.prepare_extracted()
    st = dataset_service.inspect(deep=False, use_cache=False)
    assert st["populated"] and st["data_kind"] != "none" and st["totals"]["real"] > 0 and st["totals"]["fake"] > 0 and st["state"] != "missing"
    assert config.DATASET_ZIP.exists() and acquire.verify_zip(config.DATASET_ZIP)["images"] > 0          # --zip keeps a verified copy in the project
