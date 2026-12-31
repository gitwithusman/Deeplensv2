"""App-level tests: history persistence, reports, face-detector fallback and a smoke render of every page."""
import json, importlib.util
from pathlib import Path
import numpy as np, pytest
import config
from deeplens import history, reports, preprocessing as pp, video

HAS_ST = importlib.util.find_spec("streamlit") is not None
PAGES = ["about", "features", "how_it_works", "image_scanner", "video_scanner", "dashboard", "performance",
         "mlflow_page", "documentation", "contact", "privacy", "terms", "faq"]


def test_cascade_available():
    """Face detection must work with any OpenCV build (vendored fallback in assets/)."""
    assert (config.ASSETS_DIR / "haarcascade_frontalface_default.xml").exists()
    assert not pp._cascade().empty()


def test_detect_face_info_no_face():
    face, box, n = pp.detect_face_info(np.full((300, 300, 3), 127, np.uint8))
    assert face is None and box is None and n == 0


def test_history_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "h.jsonl")
    assert history.load() == [] and history.summary()["total"] == 0
    history.record("image", "a.jpg", "FAKE", 0.91, faces=1, duration_s=0.4)
    history.record("video", "v.mp4", "REAL", 0.2, faces=5, frames=6, fake_frames=1)
    (tmp_path / "h.jsonl").open("a").write("not json\n")           # corrupted line is skipped
    s = history.summary()
    assert (s["images"], s["videos"], s["fake"], s["real"], s["frames"], s["fake_frames"]) == (1, 1, 1, 1, 6, 1)
    history.clear(); assert history.load() == []


def test_history_never_stores_media(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "h.jsonl")
    row = history.record("image", "a.jpg", "REAL", 0.1)
    assert set(row) == {"time", "type", "file", "prediction", "fake_prob", "faces", "frames", "fake_frames", "duration_s", "model_version"}


class _P:  # minimal prediction stand-in for report formatting
    label = "FAKE"; real_prob = 0.3; fake_prob = 0.7; box = (1, 2, 3, 4)


def test_reports_json_and_text():
    d = json.loads(reports.image_report("x.jpg", _P(), {"width": 10, "height": 10, "size_kb": 1, "seconds": 0.2}))
    assert d["prediction"] == "FAKE" and d["face_detected"] and d["disclaimer"]
    txt = reports.to_text(d); assert "FAKE" in txt and "NOTE" in txt
    agg = video.aggregate([0.9, 0.8]); rows = [{"face": True, "n_faces": 2, "fake_prob": .9}, {"face": False, "n_faces": 0, "fake_prob": None}]
    vd = reports.video_dict("v.mp4", agg, rows, {"every_n_seconds": 1}, {"face_stats": video.face_stats(rows)})
    assert vd["face_statistics"]["frames_without_face"] == 1 and vd["face_statistics"]["frames_with_multiple_faces"] == 1
    assert "mean of frame-level" in reports.to_text(vd)


def test_video_face_stats_empty():
    assert video.face_stats([])["sampled_frames"] == 0


@pytest.mark.skipif(not HAS_ST, reason="streamlit not installed")
@pytest.mark.parametrize("page", ["home"] + PAGES)
def test_every_page_renders(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=90); at.run()
    if page != "home":
        at.switch_page(f"views/{page}.py"); at.run()
    assert not at.exception, [e.value for e in at.exception]
