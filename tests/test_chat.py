"""Chatbot integration tests: every number the bot states must come from real model inference (smoke-test model in an isolated workspace)."""
import io, json, re, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
import config
from test_backend import env, J, smoke_png  # noqa: F401  (fixtures/helpers)


def chat(c, msg="", data=None, name="x.png", sid=None):
    form = {"message": msg}
    if sid: form["session_id"] = sid
    if data is not None:
        form["file"] = (io.BytesIO(data), name); return J(c.post("/api/chat", data=form, content_type="multipart/form-data"))
    return J(c.post("/api/chat", json=form))


def pcts(text): return [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", text)]


@pytest.fixture(autouse=True)
def _clean_sessions(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False); monkeypatch.delenv("DEEPLENS_LLM_API_KEY", raising=False)
    from backend.services import chat_service; chat_service.reset_sessions(); yield; chat_service.reset_sessions()


def test_general_chat_works_without_image(env):
    j = chat(env["c"], "hello"); d = j["data"]
    assert j["ok"] and d["analysis"] is None and "Classification" not in d["reply"] and d["session_id"] and d["suggestions"]
    d2 = chat(env["c"], "How does AI image detection work?")["data"]
    assert d2["intent"] == "how" and "softmax" in d2["reply"].lower() and d2["analysis"] is None


def test_followups_without_analysis_never_invent_a_result(env):
    for q in ("Why is this image classified as fake?", "What is the confidence percentage?", "What is the probability of it being real?"):
        d = chat(env["c"], q)["data"]
        assert d["analysis"] is None and not pcts(d["reply"]) and "haven't analysed" in d["reply"], q


def test_image_upload_uses_real_model_output(env):
    c = env["c"]; png = smoke_png("FAKE", 0)
    api = J(c.post("/api/analyze/image", data={"file": (io.BytesIO(png), "a.png")}, content_type="multipart/form-data"))["data"]
    d = chat(c, "Is this image real or fake?", png)["data"]; a = d["analysis"]
    assert a["prediction"] == api["prediction"]                                       # same trained model, same input
    assert a["real_probability"] == api["real_probability"] and a["fake_probability"] == api["fake_probability"]
    assert f"Classification: {a['prediction']}" in d["reply"] and d["assistant"]["mode"] == "rule_based"
    shown = pcts(d["reply"]); conf = round(max(a["real_probability"], a["fake_probability"]) * 100, 1)
    assert conf in shown and round(a["real_probability"] * 100, 1) in shown and round(a["fake_probability"] * 100, 1) in shown
    assert a["images"]["original"].startswith("data:image/png") and a["images"]["overlay"].startswith("data:image/png")
    assert a["gradcam_focus"]["region"] and a["model"]["architecture"] and a["report_id"]


def test_same_image_gives_identical_numbers_not_random(env):
    png = smoke_png("REAL", 1); r = [chat(env["c"], "analyze", png)["data"]["analysis"] for _ in range(3)]
    assert r[0]["real_probability"] == r[1]["real_probability"] == r[2]["real_probability"]


def test_followup_questions_use_the_last_analysis(env):
    c = env["c"]; png = smoke_png("FAKE", 2); first = chat(c, "", png); sid = first["data"]["session_id"]; a = first["data"]["analysis"]
    real = round(a["real_probability"] * 100, 1)
    r1 = chat(c, "What is the probability of it being real?", sid=sid)["data"]["reply"]; assert real in pcts(r1)
    r2 = chat(c, "What is the confidence percentage?", sid=sid)["data"]["reply"]; assert round(a["confidence"] * 100, 1) in pcts(r2)
    r3 = chat(c, f"Why is this image classified as {a['prediction'].lower()}?", sid=sid)["data"]["reply"]
    assert a["gradcam_focus"]["region"] in r3 and a["prediction"] in r3
    r4 = chat(c, "What visual patterns might indicate manipulation?", sid=sid)["data"]["reply"]; assert "not proof" in r4 or "verdict" in r4
    r5 = chat(c, "Can you analyze another image?", sid=sid)["data"]; assert r5["analysis"] is None and "image button" in r5["reply"]
    other = chat(c, "Why is this classified fake?")["data"]; assert other["analysis"] is None, "sessions must not leak into each other"


def test_bad_uploads_are_reported_not_analysed(env):
    d = chat(env["c"], "check this", b"just some text", "notes.txt")["data"]
    assert d["analysis"] is None and d["error"]["code"] == "unsupported_type" and "Classification" not in d["reply"]
    d = chat(env["c"], "check this", b"\x89PNG\r\n\x1a\n" + b"garbage", "bad.png")["data"]
    assert d["analysis"] is None and d["error"]["code"] in ("invalid_image", "unsupported_type")


def test_empty_request_is_rejected(env):
    r = env["c"].post("/api/chat", json={"message": "  "}); assert r.status_code == 400 and J(r)["error"]["code"] == "empty_message"


def test_model_unavailable_gives_no_prediction_but_chat_still_works(workspace):
    from backend.app import create_app
    from backend.services import model_service
    model_service.reset(); app = create_app(); app.config["TESTING"] = True; c = app.test_client()
    import cv2, numpy as np
    png = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))[1].tobytes()
    d = chat(c, "Is this real?", png)["data"]
    assert d["analysis"] is None and d["error"]["code"] == "model_not_ready" and "won't guess" in d["reply"] and "Classification" not in d["reply"] and not d["model"]["ready"]
    g = chat(c, "How does detection work?")["data"]; assert "softmax" in g["reply"].lower()
    st = J(c.get("/api/chat/status"))["data"]; assert st["model_ready"] is False and st["assistant_mode"] == "rule_based"


class FakeLLM(BaseHTTPRequestHandler):
    reply = "text"; status = 200
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("content-length", 0)); body = json.loads(self.rfile.read(n)); FakeLLM.last = (self.headers.get("x-api-key"), body)
        self.send_response(FakeLLM.status); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"content": [{"type": "text", "text": FakeLLM.reply}]}).encode())


@pytest.fixture
def llm(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM); threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key"); monkeypatch.setenv("DEEPLENS_LLM_BASE_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    FakeLLM.status = 200; yield FakeLLM; srv.shutdown()


def test_llm_text_is_used_only_when_numbers_are_verified(env, llm):
    c = env["c"]; png = smoke_png("FAKE", 3)
    llm.reply = "Happy to help! This looks like something the network flagged; no specific numbers here."
    d = chat(c, "Is it fake?", png)["data"]
    assert d["assistant"]["mode"] == "llm" and llm.last[0] == "test-key"
    facts = llm.last[1]["system"]; assert str(d["analysis"]["fake_probability"]) in facts, "the LLM must be given the verified probabilities"
    assert d["reply"].startswith("Image analysis completed.") and "Happy to help" in d["reply"]
    llm.reply = "I'm 99.97% sure this is fake because of the pixels."             # invented number -> rejected
    d = chat(c, "Is it fake?", png)["data"]
    assert d["assistant"]["mode"] == "rule_based" and "99.97" not in d["reply"] and "discarded" in d["assistant"]["note"]
    llm.reply = "x"; llm.status = 500                                              # LLM outage -> grounded fallback
    d = chat(c, "How does detection work?")["data"]; assert d["assistant"]["mode"] == "rule_based" and "softmax" in d["reply"].lower()
    st = J(c.get("/api/chat/status"))["data"]; assert st["assistant_mode"] == "llm" and "key" not in json.dumps(st).lower().replace("llm_configured", "")


def test_llm_not_called_to_discuss_a_missing_analysis(env, llm):
    llm.last = None; d = chat(env["c"], "Why is this fake?")["data"]
    assert llm.last is None and "haven't analysed" in d["reply"]


def test_every_page_loads_with_light_theme_and_no_missing_assets(env):
    import re, pathlib
    c = env["c"]; pages = sorted(p.stem for p in pathlib.Path(config.ROOT, "frontend").glob("*.html"))
    seen = set()
    for name in pages:
        r = c.get("/" if name == "index" else f"/{name}"); assert r.status_code in (200, 404), name
        html = r.get_data(as_text=True); assert 'content="#ffffff"' in html and "theme-light.css" in html, name
        for ref in re.findall(r'(?:src|href)="(/(?:css|js|vendor|assets)/[^"#?]+)"', html):
            if ref not in seen:
                seen.add(ref); assert c.get(ref).status_code == 200, f"missing asset {ref} on {name}"
    assert "/js/scene3d.js" in seen and "/js/chatbot.js" in seen and c.get("/chat").status_code == 200
    csp = c.get("/").headers.get("Content-Security-Policy", ""); assert "script-src 'self'" in csp and "cdn" not in csp
