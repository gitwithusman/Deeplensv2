"""Dataset acquisition tests. A real local HTTP server (with Range + redirect support and a deliberately interrupted first transfer)
serves a ZIP built from test images laid out like CIFAKE. These images are test fixtures only; nothing here touches data/."""
import threading, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np, pytest
import config
from deeplens import acquire, dataset as ds


def make_zip(path, per=24, layout="cifake", corrupt_member=False, dup=False):
    import make_smoke_data as mk
    rng = np.random.default_rng(1)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        def add(name, fake):
            ok, enc = cv2.imencode(".png", mk.synth(np.random.default_rng(int(rng.integers(1e9))), fake)); z.writestr(name, enc.tobytes())
        for split in ("train", "test") if layout == "cifake" else (None,):
            for cls in ("REAL", "FAKE"):
                for i in range(per if split != "test" else per // 3):
                    add(f"{split + '/' if split else ''}{cls}/{i} ({i % 4 + 1}).png".replace(" (", f"_{split}_(" if False else " ("), cls == "FAKE")
        if dup:                                                    # identical pixels in train and test
            z.writestr("test/REAL/dup.png", z.read("train/REAL/0 (1).png"))
    return path


class Handler(BaseHTTPRequestHandler):
    data = b""; interrupt = False; hits = []
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/redir":
            self.send_response(302); self.send_header("Location", "/file.zip"); self.end_headers(); return
        if self.path == "/missing":
            self.send_response(404); self.end_headers(); return
        if self.path == "/private":
            self.send_response(401); self.end_headers(); return
        Handler.hits.append(self.headers.get("Range"))
        rng = self.headers.get("Range"); body = Handler.data; start = 0
        if rng:
            start = int(rng.split("=")[1].split("-")[0]); self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body)-1}/{len(body)}")
        else:
            self.send_response(200)
        chunk = body[start:]
        self.send_header("Content-Length", str(len(chunk))); self.end_headers()
        if Handler.interrupt and not rng:                      # first transfer dies half-way
            Handler.interrupt = False; self.wfile.write(chunk[: len(chunk) // 2]); self.wfile.flush(); self.connection.close(); return
        self.wfile.write(chunk)


@pytest.fixture
def server(tmp_path):
    src = make_zip(tmp_path / "src.zip"); Handler.data = src.read_bytes(); Handler.hits = []; Handler.interrupt = False
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler); threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"; srv.shutdown()


def test_interrupted_download_resumes_and_zip_verifies(workspace, server, monkeypatch):
    monkeypatch.setattr(acquire.time, "sleep", lambda s: None)
    Handler.interrupt = True
    dest = acquire.download_file(server + "/file.zip", workspace / "a.zip", retries=4, log=lambda m: None)
    assert any(h and h.startswith("bytes=") for h in Handler.hits), "second attempt must use a Range request"
    assert dest.read_bytes() == Handler.data and not dest.with_suffix(".zip.part").exists()
    info = acquire.verify_zip(dest); assert info["images"] == 24 * 2 + 8 * 2


def test_redirect_and_http_errors(workspace, server, monkeypatch):
    monkeypatch.setattr(acquire.time, "sleep", lambda s: None)
    acquire.download_file(server + "/redir", workspace / "r.zip", log=lambda m: None); assert (workspace / "r.zip").exists()
    with pytest.raises(acquire.AcquireError, match="404"): acquire.download_file(server + "/missing", workspace / "m.zip", retries=1)
    with pytest.raises(acquire.AuthRequired): acquire.download_file(server + "/private", workspace / "p.zip", retries=1)


def test_sha256_mismatch_deletes_file(workspace, server):
    with pytest.raises(acquire.AcquireError, match="SHA-256"):
        acquire.download_file(server + "/file.zip", workspace / "s.zip", expected_sha256="0" * 64, log=lambda m: None)
    assert not (workspace / "s.zip").exists()


def test_verify_rejects_html_error_page_corrupt_and_imageless_zip(workspace):
    f = workspace / "x.zip"; f.write_text("<html>sign in</html>")
    with pytest.raises(acquire.AcquireError, match="not a valid ZIP"): acquire.verify_zip(f)
    with zipfile.ZipFile(workspace / "t.zip", "w") as z: z.writestr("readme.txt", "hi")
    with pytest.raises(acquire.AcquireError, match="no JPG/PNG"): acquire.verify_zip(workspace / "t.zip")
    good = make_zip(workspace / "g.zip"); raw = bytearray(good.read_bytes()); raw[200] ^= 0xFF; (workspace / "bad.zip").write_bytes(bytes(raw))
    with pytest.raises(acquire.AcquireError): acquire.verify_zip(workspace / "bad.zip")


def test_zip_slip_is_refused(workspace):
    with zipfile.ZipFile(workspace / "evil.zip", "w") as z: z.writestr("../../evil.png", b"x")
    with pytest.raises(acquire.AcquireError, match="Unsafe"): acquire.safe_extract(workspace / "evil.zip", workspace / "out")


def test_full_pipeline_layout_prepare_and_idempotence(workspace, server, monkeypatch):
    monkeypatch.setattr(acquire.time, "sleep", lambda s: None)
    rep = acquire.acquire("url", url=server + "/file.zip", log=lambda m: None)
    c = rep["counts"]
    assert all(c[s][k] > 0 for s in ("train", "validation", "test") for k in ("REAL", "FAKE"))
    assert (config.EXTRACTED_DIR / "train" / "REAL").is_dir() and config.DATASET_ZIP.exists()
    assert sum(c[s][k] for s in c for k in c[s]) == 24 * 2 + 8 * 2                      # nothing lost, nothing invented
    assert not (config.DATASETS_DIR / "_extract_tmp").exists()
    n_hits = len(Handler.hits)
    again = acquire.acquire("url", url=server + "/file.zip", log=lambda m: None)         # no repeated download
    assert again["reused"] and len(Handler.hits) == n_hits
    stats = ds.prepare_extracted()
    assert stats["total_images"] == sum(c[s][k] for s in c for k in c[s]) - stats["rejected"]["total"]
    sp = ds.load_splits(); assert set(sp.split) == {"train", "val", "test"}
    assert not (set(sp[sp.split == "test"].sha1) & set(sp[sp.split == "train"].sha1))


def test_cross_split_duplicates_and_corrupt_files_are_excluded(workspace, tmp_path):
    z = make_zip(tmp_path / "d.zip", dup=True)
    acquire.acquire("auto", local_zip=z, log=lambda m: None)
    bad = config.EXTRACTED_DIR / "train" / "FAKE" / "broken.png"; bad.write_bytes(b"\x89PNG not really")
    stats = ds.prepare_extracted()
    rej = __import__("pandas").read_csv(config.DATA_PROCESSED / "rejected.csv")
    assert any("duplicate" in r for r in rej.reason) and any("corrupted" in r for r in rej.reason)
    assert stats["rejected"]["total"] >= 2


def test_archive_without_class_folders_is_reported(workspace, tmp_path):
    with zipfile.ZipFile(tmp_path / "n.zip", "w") as z:
        ok, enc = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8)); z.writestr("pictures/a.png", enc.tobytes())
    with pytest.raises(acquire.AcquireError, match="REAL / FAKE"): acquire.acquire("auto", local_zip=tmp_path / "n.zip", log=lambda m: None)


def test_flat_dataset_gets_group_split_and_max_per_class(workspace, tmp_path):
    z = make_zip(tmp_path / "f.zip", per=60, layout="flat")
    rep = acquire.acquire("auto", local_zip=z, max_per_class=45, log=lambda m: None, seed=3)
    c = rep["counts"]; assert sum(c[s]["REAL"] for s in c) == 45 and sum(c[s]["FAKE"] for s in c) == 45


def test_no_source_available_fails_honestly_without_creating_data(workspace, monkeypatch):
    monkeypatch.setattr(acquire, "kaggle_credentials", lambda: (_ for _ in ()).throw(acquire.AuthRequired("no token")))
    monkeypatch.setattr(acquire, "_hf_json", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(acquire.AcquireError) as e: acquire.acquire("auto", log=lambda m: None)
    assert "kaggle" in str(e.value) and "huggingface" in str(e.value) and "--zip" in str(e.value)
    assert not config.EXTRACTED_DIR.exists() and not config.DATASET_ZIP.exists()


def test_huggingface_parquet_conversion_and_label_parsing(workspace, tmp_path):
    import pandas as pd, make_smoke_data as mk
    card = "dataset_info:\n  features:\n  - name: label\n    dtype:\n      class_label:\n        names:\n          '0': FAKE\n          '1': REAL\n"
    names = acquire.parse_label_names(card); assert names == {0: "FAKE", 1: "REAL"}
    rows = [{"image": {"bytes": cv2.imencode(".png", mk.synth(np.random.default_rng(i), i % 2 == 0))[1].tobytes()}, "label": i % 2} for i in range(6)]
    pq = tmp_path / "train-0000.parquet"; pd.DataFrame(rows).to_parquet(pq)
    n = acquire.parquet_to_images(pq, tmp_path / "out", names, "train")
    assert n == 6 and len(list((tmp_path / "out/train/FAKE").glob("*.png"))) == 3
    with pytest.raises(acquire.AcquireError): acquire.parquet_to_images(pq, tmp_path / "o2", {0: "CAT", 1: "DOG"}, None)
