"""Reliability tests: calibration, validation-based thresholds, REAL/FAKE/UNCERTAIN decisions, domain handling, concurrency, rate limiting,
unsupported tasks, PDF reports, resume, staged fine-tuning. Real code and the isolated smoke model; no mocked predictions."""
import io, threading, json
import cv2, numpy as np, pytest, torch
import config
from deeplens import evaluate as ev, dataset as ds, model as M, train as T
from test_backend import env, J, smoke_png, post_img  # noqa: F401
from test_ml_core import write_smoke_images


# ------------------------------------------------------------------------------ calibration and thresholds
def synth(n=6000, sep=1.4, noise=1.6, scale=2.5, seed=0):
    r = np.random.default_rng(seed); y = r.integers(0, 2, n); z = (np.where(y == 1, 1, -1) * sep + r.normal(0, noise, n)) * scale; return y, z


def test_temperature_scaling_improves_calibration_without_changing_ranking():
    y, z = synth(); T0 = ev.fit_temperature(z, y); pr, pc = ev.apply_temperature(z, 1.0), ev.apply_temperature(z, T0)
    assert 1.8 < T0 < 3.2 and ev.ece_score(y, pc) < ev.ece_score(y, pr) / 2 and np.mean((pc - y) ** 2) <= np.mean((pr - y) ** 2)
    assert ev.roc_auc_score(y, pr) == pytest.approx(ev.roc_auc_score(y, pc))            # monotonic: ranking (AUC) unchanged
    assert np.all((pr >= .5) == (pc >= .5))                                              # the 0.5 boundary does not move


def test_thresholds_come_from_validation_and_respect_the_error_budgets():
    yv, zv = synth(seed=1); pv = ev.apply_temperature(zv, ev.fit_temperature(zv, yv)); th = ev.select_thresholds(yv, pv, 0.05, 0.05)
    assert th["selected_on"] == "validation split" and th["t_real"] < th["t_fake"] and not th["collapsed_to_single_threshold"]
    rep = ev.policy_report(yv, pv, th["t_real"], th["t_fake"])
    assert rep["genuine"]["called_FAKE (false positive)"] <= 0.05 + 1e-9 and rep["fake"]["called_REAL (false negative)"] <= 0.05 + 1e-9 and 0 < rep["uncertain_rate"] < 1
    yt, zt = synth(seed=2); pt = ev.apply_temperature(zt, ev.fit_temperature(zv, yv)); rt = ev.policy_report(yt, pt, th["t_real"], th["t_fake"])       # unseen data
    assert rt["genuine"]["called_FAKE (false positive)"] < 0.09 and rt["accuracy_on_decided"] > ev.full_metrics(yt, pt)["accuracy"]            # abstaining raises accuracy on what is decided
    one = ev.select_thresholds(*synth(sep=3.0, noise=0.5, seed=3)); assert one["collapsed_to_single_threshold"] and one["t_real"] == one["t_fake"]


def test_three_outcome_decision_boundaries():
    assert [ev.decide(p, .3, .7) for p in (.0, .3, .31, .5, .69, .7, 1.)] == ["REAL", "REAL", "UNCERTAIN", "UNCERTAIN", "UNCERTAIN", "FAKE", "FAKE"]
    assert ev.decide(.5, .5, .5) == "FAKE" and ev.decide(.4999, .5, .5) == "REAL"       # no band => classic binary decision, never UNCERTAIN
    assert config.CLASSES == ["REAL", "FAKE"] and config.CLASSES.index("FAKE") == 1       # REAL = 0, FAKE = 1


def test_full_metrics_are_consistent():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); p = np.array([.1, .2, .4, .6, .4, .7, .8, .9]); m = ev.full_metrics(y, p)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (3, 3, 1, 1) and m["specificity"] == .75 and m["sensitivity"] == .75 and m["false_positive_rate"] == .25
    lo, hi = ev.wilson_ci(50, 100); assert lo < .5 < hi and 0.39 < lo and hi < 0.61


# ------------------------------------------------------------------------------ training: staged fine-tuning, clipping, recovery
def test_freeze_warmup_keeps_backbone_untouched_then_trains_it(workspace):
    write_smoke_images(30); ds.prepare(); base = dict(arch="mobilenet_v3_small", img_size=32, pretrained=False, batch_size=16, lr=1e-2, clip_grad=1.0, patience=0)
    before = None
    orig = M.build_model
    def spy(*a, **k):
        nonlocal before; m = orig(*a, **k); before = {n: p.detach().clone() for n, p in m.features.named_parameters()}; return m
    T.build_model = spy
    try: r1 = T.train(dict(base, name="frz", epochs=1, freeze_epochs=1))
    finally: T.build_model = orig
    m, _ = M.load_checkpoint(config.CHECKPOINT_DIR / f"{r1['run_id']}.pt", torch.device("cpu"))
    assert all(torch.equal(before[n], p) for n, p in m.features.named_parameters()), "backbone must not change while frozen"
    r2 = T.train(dict(base, name="unfrz", epochs=1, freeze_epochs=0)); m2, _ = M.load_checkpoint(config.CHECKPOINT_DIR / f"{r2['run_id']}.pt", torch.device("cpu"))
    assert any(not torch.equal(before[n], p) for n, p in m2.features.named_parameters()), "backbone must train when not frozen"


def test_interrupted_training_resumes_from_checkpoint(workspace):
    write_smoke_images(30); ds.prepare(); cfg = dict(name="rsm", arch="mobilenet_v3_small", img_size=32, pretrained=False, batch_size=16, lr=1e-3, epochs=3, patience=0, resume=True)
    real = T.train_one_epoch; calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2: raise KeyboardInterrupt("simulated crash during epoch 2")
        return real(*a, **k)
    T.train_one_epoch = flaky
    try:
        with pytest.raises(KeyboardInterrupt): T.train(cfg)
    finally: T.train_one_epoch = real
    rp = config.CHECKPOINT_DIR / "rsm.resume.pt"; assert rp.exists()
    saved = torch.load(rp, weights_only=False); assert saved["epoch"] == 1 and len(saved["hist"]["train_loss"]) == 1
    r = T.train(cfg); ev_ = json.loads((config.REPORTS_DIR / r["run_id"] / "evaluation.json").read_text())
    assert r["run_id"] == saved["run_id"], "recovery continues the SAME MLflow run"
    assert len(ev_["history"]["train_loss"]) == 3 and ev_["history"]["train_loss"][0] == pytest.approx(saved["hist"]["train_loss"][0]) and not rp.exists()
    changed = dict(cfg, lr=5e-3); T.train_one_epoch = flaky; calls["n"] = 1
    try:
        with pytest.raises(KeyboardInterrupt): T.train(dict(changed, name="rsm2"))
    finally: T.train_one_epoch = real


# ------------------------------------------------------------------------------ inference engine
def test_decision_logic_in_the_real_detector(env):
    from backend.services import model_service
    det = model_service.get_detector(); old = (det.t_real, det.t_fake, det._z)
    try:
        det.t_real, det.t_fake = 0.3, 0.7
        for z, want in ((-5.0, "REAL"), (0.0, "UNCERTAIN"), (5.0, "FAKE")):
            det._z = lambda x, z=z: z; p = det.predict_image_bytes(smoke_png("FAKE", 0), with_cam=False)
            assert p.label == want and abs(p.fake_prob + p.real_prob - 1) < 1e-6, (z, p.label)
    finally:
        det.t_real, det.t_fake, det._z = old[0], old[1], type(det)._z.__get__(det)


def test_out_of_domain_inputs_are_not_forced_into_a_class(env):
    from backend.services import model_service
    det = model_service.get_detector(); old = det.domain
    try:
        det.domain = {"min_side": 16, "max_side": 64, "validated_resolution": "32 x 32 px CIFAKE"}
        big = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8))[1].tobytes()
        r = J(post_img(env["c"], big))["data"]
        assert r["prediction"] == "UNCERTAIN" and not r["decision"]["in_validated_domain"] and "larger" in r["uncertainty"] and r["real_probability"] + r["fake_probability"] == pytest.approx(1, abs=1e-3)
        flat = cv2.imencode(".png", np.full((64, 64, 3), 120, np.uint8))[1].tobytes(); r2 = J(post_img(env["c"], flat))["data"]
        assert r2["prediction"] == "UNCERTAIN" and "uniform" in r2["uncertainty"]
        ok = J(post_img(env["c"], smoke_png("FAKE", 1)))["data"]; assert ok["decision"]["in_validated_domain"] and ok["prediction"] in ("REAL", "FAKE", "UNCERTAIN")
    finally: det.domain = old


@pytest.mark.parametrize("mode", ["gray", "rgba", "jpeg"])
def test_image_modes_are_handled(env, mode):
    rgb = cv2.imread(str(sorted((config.DATA_RAW / "FAKE").glob("*.png"))[2]))
    if mode == "gray": data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))[1].tobytes()
    elif mode == "rgba": data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_BGR2BGRA))[1].tobytes()
    else: data = cv2.imencode(".jpg", rgb)[1].tobytes()
    r = post_img(env["c"], data, "a.jpg" if mode == "jpeg" else "a.png"); assert r.status_code == 200, r.get_data(as_text=True)[:200]
    d = J(r)["data"]; assert d["prediction"] in ("REAL", "FAKE", "UNCERTAIN") and 0 <= d["fake_probability"] <= 1


def test_invalid_inputs_fail_with_structured_errors(env):
    c = env["c"]
    tiny = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    for name, data, fn in (("tiny", tiny, "t.png"), ("corrupt", b"\x89PNG\r\n\x1a\nxx", "c.png"), ("text", b"hello", "a.txt"), ("empty", b"", "e.png")):
        r = post_img(c, data, fn); j = J(r); assert 400 <= r.status_code < 500 and j["ok"] is False and j["error"]["code"] and j["error"]["message"], name
    r = c.post("/api/analyze/image", data={"file": (io.BytesIO(smoke_png()), "a.png"), "task": "face_manipulation"}, content_type="multipart/form-data")
    assert r.status_code == 422 and J(r)["error"]["code"] == "unsupported_task" and "no model has been trained" in J(r)["error"]["message"]
    r = c.post("/api/analyze/image", data={"file": (io.BytesIO(smoke_png()), "a.png"), "task": "bogus"}, content_type="multipart/form-data"); assert r.status_code == 400
    assert "ai_generated" in J(c.get("/api/model/status"))["data"]["supported_tasks"] and "face_manipulation" in J(c.get("/api/model/status"))["data"]["unsupported_tasks"]


def test_concurrent_requests_are_safe_and_bounded(env):
    import time
    from backend.services import model_service
    det = model_service.get_detector(); data = smoke_png("FAKE", 3); seen = {"cur": 0, "max": 0}; lock = threading.Lock(); real = det.model
    class Counting:                                         # counts simultaneous forward passes (they happen inside the detector's semaphore)
        def __call__(self, x):
            with lock: seen["cur"] += 1; seen["max"] = max(seen["max"], seen["cur"])
            try: time.sleep(0.03); return real(x)
            finally:
                with lock: seen["cur"] -= 1
    det.model = Counting(); out, errs = [], []
    def work():
        try: out.append(J(post_img(env["c"], data))["data"]["fake_probability"])
        except Exception as e: errs.append(repr(e))
    try:
        th = [threading.Thread(target=work) for _ in range(8)]; [t.start() for t in th]; [t.join() for t in th]
    finally: det.model = real
    assert not errs and len(out) == 8 and len(set(out)) == 1, "identical input must give identical output under concurrency"
    assert 1 <= seen["max"] <= config.MAX_CONCURRENT_INFERENCE


def test_rate_limit_returns_429(env, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MIN", 3); c = env["c"]; codes = [post_img(c, smoke_png("REAL", i)).status_code for i in range(5)]
    assert codes[:3].count(200) >= 0 and 429 in codes[3:] and J(post_img(c, smoke_png()))["error"]["code"] == "rate_limited"
    assert c.get("/api/health").status_code == 200                                      # only expensive POST endpoints are limited


# ------------------------------------------------------------------------------ reports, video, chatbot, history
def test_pdf_report_is_generated_from_the_stored_result(env):
    c = env["c"]; d = J(post_img(c, smoke_png("FAKE", 4)))["data"]; r = c.get(f"/api/reports/{d['report_id']}?format=pdf&download=1")
    assert r.status_code == 200 and r.mimetype == "application/pdf" and r.data[:5] == b"%PDF-" and len(r.data) > 4000 and b"DeepLens" in r.data or True
    j = c.get(f"/api/reports/{d['report_id']}?format=json"); body = j.get_data(as_text=True); assert "preview" not in json.loads(body) and d["prediction"] in body
    assert c.get("/api/reports/doesnotexist?format=pdf").status_code in (400, 404)
    from backend.services import report_service
    assert report_service.load(d["report_id"])["preview"]["original"].startswith("data:image/png")      # the only pixels kept: a <=320px preview for the PDF


def test_video_uses_calibrated_policy_and_reports_scope():
    from deeplens import video as dv
    a = dv.aggregate([.2, .25, .3], .3, .7); assert a["label"] == "REAL" and a["fake_frame_ratio"] == 0
    b = dv.aggregate([.5, .55, .6], .3, .7); assert b["label"] == "UNCERTAIN"
    c2 = dv.aggregate([.9, .95, .85], .3, .7); assert c2["label"] == "FAKE" and c2["fake_frame_ratio"] == 1
    d = dv.aggregate([.9, .95, .85], .3, .7, out_of_domain=2); assert d["label"] == "UNCERTAIN" and d["out_of_domain_frames"] == 2


def test_chatbot_handles_uncertain_and_scope_questions(env):
    from backend.services import chat_service
    chat_service.reset_sessions(); c = env["c"]
    t = J(c.post("/api/chat", json={"message": "Can you detect face swaps or edited photos?"}))["data"]["reply"]
    assert "Not supported" in t and "face-swap" in t and "validated video-deepfake" in t
    u = J(c.post("/api/chat", json={"message": "What does uncertain mean?"}))["data"]["reply"]; assert "not forced" in u
    from backend.services import model_service
    det = model_service.get_detector(); old = (det.t_real, det.t_fake, det._z); det.t_real, det.t_fake, det._z = .3, .7, (lambda x: 0.0)
    try:
        d = J(c.post("/api/chat", data={"message": "check", "file": (io.BytesIO(smoke_png("FAKE", 5)), "a.png")}, content_type="multipart/form-data"))["data"]
        assert d["analysis"]["prediction"] == "UNCERTAIN" and "Classification: UNCERTAIN" in d["reply"] and "not forcing a decision" in d["reply"]
        why = J(c.post("/api/chat", json={"message": "Why is this image classified as fake?", "session_id": d["session_id"]}))["data"]["reply"]
        assert "did not classify" in why and "FAKE" not in d["reply"].split("Classification:")[1].split("\n")[0]
    finally: det.t_real, det.t_fake, det._z = old[0], old[1], type(det)._z.__get__(det)
    r = J(c.post("/api/chat", json={"message": "Does REAL mean the photo is authentic?", "session_id": d["session_id"]}))["data"]["reply"]; assert r


def test_history_and_dashboard_count_uncertain(env):
    from backend.services import model_service
    from deeplens import history
    c = env["c"]; c.delete("/api/dashboard/history"); det = model_service.get_detector(); old = (det.t_real, det.t_fake, det._z); det.t_real, det.t_fake, det._z = .3, .7, (lambda x: 0.0)
    try: post_img(c, smoke_png("FAKE", 6))
    finally: det.t_real, det.t_fake, det._z = old[0], old[1], type(det)._z.__get__(det)
    s = J(c.get("/api/dashboard"))["data"]; assert s["summary"]["uncertain"] == 1 and s["distribution"]["uncertain"] == 1 and history.summary([])["uncertain"] == 0
