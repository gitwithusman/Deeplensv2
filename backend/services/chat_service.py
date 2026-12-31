"""DeepLens assistant.

Rules that make the chatbot trustworthy:
  * An image is "analysed" ONLY after image_service.analyze() (the trained PyTorch model) returned successfully. Every probability the
    assistant states comes from that result or from the saved evaluation report; nothing is random, cached from elsewhere or invented.
  * If the model is missing/broken the assistant says so and gives NO classification. General chat keeps working.
  * An optional LLM (Anthropic Messages API, enabled by ANTHROPIC_API_KEY) may phrase answers. Its text is accepted only if every percentage
    it mentions is one of the verified numbers; otherwise the grounded rule-based text is used. The result card is always built by code.
"""
from __future__ import annotations
import json, logging, os, re, threading, time, urllib.error, urllib.request, uuid
import config as core
from backend.services import image_service, model_service
from backend.utils.validators import ApiError

log = logging.getLogger("deeplens.chat")
MAX_SESSIONS, SESSION_TTL, MAX_TURNS, MAX_MESSAGE = 500, 2 * 3600, 12, 2000
_sessions: dict[str, dict] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------------------------------------- sessions
def _session(sid: str | None) -> tuple[str, dict]:
    now = time.time()
    with _lock:
        for k in [k for k, v in _sessions.items() if now - v["t"] > SESSION_TTL]:
            _sessions.pop(k, None)
        if len(_sessions) >= MAX_SESSIONS:
            _sessions.pop(min(_sessions, key=lambda k: _sessions[k]["t"]), None)
        sid = sid if sid and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", sid) else uuid.uuid4().hex
        s = _sessions.setdefault(sid, {"t": now, "turns": [], "last": None, "count": 0})
        s["t"] = now
        return sid, s


def reset_sessions() -> None:
    with _lock:
        _sessions.clear()


def forget(sid: str) -> bool:
    with _lock:
        return _sessions.pop(sid, None) is not None


# ---------------------------------------------------------------------------------------------- LLM (optional)
def llm_settings() -> dict:
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("DEEPLENS_LLM_API_KEY") or ""
    return {"key": key, "model": os.environ.get("DEEPLENS_LLM_MODEL", "claude-sonnet-5-5"),
            "base": os.environ.get("DEEPLENS_LLM_BASE_URL", "https://api.anthropic.com").rstrip("/"), "timeout": 25}


def llm_configured() -> bool:
    return bool(llm_settings()["key"])


SYSTEM_PROMPT = (
    "You are the DeepLens assistant inside an AI image-authenticity website. DeepLens uses a trained PyTorch CNN that outputs P(REAL) and P(FAKE) "
    "for a whole image. Be friendly, clear and concise (under 170 words, plain text, no markdown tables).\n"
    "HARD RULES: (1) Only state probabilities, confidence, class names or metrics that appear in VERIFIED_FACTS. Never estimate or invent numbers. "
    "(2) If VERIFIED_FACTS has no image analysis, never claim an image was analysed and never guess a label; invite the user to attach an image. "
    "(3) The model gives an estimate, not proof; mention limits when relevant (training data, one generator, compression, edits). "
    "(4) Grad-CAM shows where the network looked; it does not prove manipulation. "
    "(5) The label is REAL, FAKE or UNCERTAIN; never turn UNCERTAIN into a guess - explain why the platform cannot decide, and never say REAL proves authenticity. "
    "(6) DeepLens detects AI-generated images only; it does not detect face swaps, edits or splicing, and its video mode is just the image model on sampled frames. "
    "(7) You may answer general questions too, but stay honest about uncertainty."
)


def _llm_call(history: list[dict], facts: dict) -> str | None:
    st = llm_settings()
    if not st["key"]:
        return None
    msgs = [{"role": t["role"], "content": t["text"]} for t in history[-MAX_TURNS:] if t["text"].strip()]
    if not msgs or msgs[-1]["role"] != "user":
        return None
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    system = SYSTEM_PROMPT + "\n\nVERIFIED_FACTS (JSON):\n" + json.dumps(facts, ensure_ascii=False)
    body = json.dumps({"model": st["model"], "max_tokens": 500, "system": system, "messages": msgs}).encode()
    req = urllib.request.Request(st["base"] + "/v1/messages", data=body, method="POST",
                                 headers={"content-type": "application/json", "x-api-key": st["key"], "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=st["timeout"]) as r:
            data = json.loads(r.read().decode("utf-8"))
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip() or None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.warning("LLM call failed: %s", type(e).__name__)
        raise


_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def allowed_percentages(facts: dict) -> list[float]:
    """The ONLY percentages an LLM may quote: probabilities/metrics (0-1, shown x100) and the Grad-CAM area (already in %)."""
    out: list[float] = []
    def prob(v):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
            out.append(float(v) * 100)
    a = facts.get("image_analysis") or {}
    for k in ("real_probability", "fake_probability", "confidence", "raw_fake_probability"):
        prob(a.get(k))
    fo = a.get("gradcam_focus") or {}
    if isinstance(fo.get("strong_area_percent"), (int, float)):
        out.append(float(fo["strong_area_percent"]))
    m = facts.get("model") or {}
    for v in (m.get("test_metrics") or {}).values():
        prob(v)
    prob(m.get("validation_f1"))
    return out


def grounded(text: str, facts: dict) -> bool:
    """True only if every percentage written in `text` equals a verified number (same decimals; whole numbers may be rounded)."""
    ok = allowed_percentages(facts)
    for raw in _PCT.findall(text):
        v = float(raw)
        if "." in raw:
            if not any(abs(v - a) < 0.06 for a in ok):
                return False
        elif not any(abs(v - a) <= 0.5 for a in ok):
            return False
    return True


# ---------------------------------------------------------------------------------------------- facts + cards
def _pct(p: float) -> str:
    return f"{p * 100:.1f}%"


def model_facts() -> dict:
    st = model_service.status()
    tm = st.get("test_metrics") or {}
    return {"model_ready": bool(st.get("ready")), "architecture": st.get("architecture"), "input_size": st.get("input_size"), "device": st.get("device"),
            "trained_on": st.get("data_kind"), "validation_f1": st.get("val_f1"),
            "test_metrics": {k: tm[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc") if k in tm} or None, "warning": st.get("warning")}


def card_from(result: dict) -> dict:
    """Everything the UI needs to draw the result card. Built from the real inference result only."""
    imgs = result.get("images") or {}
    return {"filename": result["filename"], "prediction": result["prediction"], "real_probability": result["real_probability"],
            "fake_probability": result["fake_probability"], "confidence": max(result["real_probability"], result["fake_probability"]),
            "model": {k: result["model"].get(k) for k in ("architecture", "run_name", "data_kind", "device", "input")},
            "processing_seconds": result["processing_seconds"], "analysis_date": result["analysis_date"], "report_id": result.get("report_id"),
            "gradcam_focus": result.get("gradcam_focus"), "image": result["image"], "uncertainty": result.get("uncertainty"), "decision": result.get("decision"), "scope": result.get("scope"),
            "raw_fake_probability": result.get("raw_fake_probability"),
            "images": {"original": imgs.get("original"), "overlay": imgs.get("overlay"), "heatmap": imgs.get("heatmap")}}


def _remember(s: dict, result: dict) -> None:
    c = card_from(result); c["images"] = {}                                   # no pixels are kept in the session
    s["last"] = c; s["count"] += 1


def _facts(s: dict) -> dict:
    return {"image_analysis": s["last"], "images_analysed_in_this_chat": s["count"], **{"model": model_facts()}}


def _analysis_text(c: dict) -> str:
    cls, conf = c["prediction"], c["confidence"]
    t = ["Image analysis completed.", "", f"Classification: {cls}"]
    if cls == "UNCERTAIN":
        t += [f"Model scores: REAL {_pct(c['real_probability'])} · FAKE {_pct(c['fake_probability'])}", "",
              "Explanation: " + (c.get("uncertainty") or "the evidence is not strong enough to call this image REAL or FAKE."),
              "I am not forcing a decision: an uncertain result means the platform cannot make a reliable call on this image."]
    else:
        t += [f"Model score for {cls}: {_pct(conf)} (calibrated output of the trained network, not a guarantee of correctness)",
              f"P(REAL) = {_pct(c['real_probability'])}   P(FAKE) = {_pct(c['fake_probability'])}", ""]
        t.append("Explanation: the trained model found this image more consistent with the AI-generated images it saw during training than with the real photographs."
                 if cls == "FAKE" else "Explanation: the trained model found this image more consistent with the real photographs it saw during training than with the AI-generated images.")
    sc = c.get("scope") or {}
    if sc.get("faces_detected") and cls != "UNCERTAIN":
        t.append("Faces were found, but this model checks the whole image for AI-generation evidence; it does not detect face swaps or face manipulation.")
    t.append("This is a model estimate, not proof of how the image was made." + (" A REAL result does not confirm authenticity." if cls == "REAL" else ""))
    if c["model"].get("data_kind") == "smoke_test":
        t.append("WARNING: this model was trained on synthetic smoke-test data only to prove the pipeline runs - its predictions are not meaningful.")
    return "\n".join(t)


def _metrics_sentence(f: dict) -> str:
    tm = f.get("test_metrics")
    if not tm:
        return "No held-out test evaluation is stored for this model yet, so I can't quote an accuracy figure."
    acc = tm.get("accuracy"); f1 = tm.get("f1")
    bits = ([f"accuracy {_pct(acc)}"] if acc is not None else []) + ([f"F1 {_pct(f1)}"] if f1 is not None else [])
    return "On its held-out test split this model scored " + " and ".join(bits) + ". That only describes images like the training data."


# ---------------------------------------------------------------------------------------------- intents (rule-based, grounded)
INTENTS = [
    ("thanks", r"\b(thanks|thank you|thx|great job)\b"),
    ("uncertain", r"uncertain|why .*(not sure|no (clear )?(answer|decision))|what does uncertain mean|can.t (decide|tell)"),
    ("tasks", r"face.?swap|face manipulat|deep.?fake|supported (task|detection|categor)|what (can|do) you detect|edit(ed|ing)|photoshop|splic|inpaint"),
    ("again", r"(another|next|new|more)\s+(image|photo|picture)|analy[sz]e\s+(it|this|that)?\s*again|try\s+(another|again)|upload"),
    ("why", r"\bwhy\b.*\b(fake|real|classif|label|predict|decid|think)|\bhow (did|do) you (know|decide|conclude)|\bexplain (the|this) (result|prediction)"),
    ("prob_real", r"(probab\w*|chance|likelihood|how (likely|real)).*\breal\b|\breal\b.*(probab|chance|likelihood|percent|%)|p\(real\)"),
    ("prob_fake", r"(probab\w*|chance|likelihood).*\b(fake|ai|generated)\b|p\(fake\)"),
    ("confidence", r"confiden\w*|how (sure|certain|confident)|percent|\bscore\b|how (likely|accurate) is (this|that|the) (result|prediction)"),
    ("patterns", r"(visual|pattern|sign|clue|artifact|tell|indicat|spot|look for).*(fake|manipulat|ai|generated|edit|deepfake)|(fake|manipulat|ai[- ]generated).*(look like|sign|clue|pattern)|manipulat"),
    ("heatmap", r"grad.?cam|heat ?map|where.*(look|focus)|highlight|saliency"),
    ("how", r"how (does|do|is|are)\b.*(detect|work|classif|model|train|learn|cnn|network)|what is (ai|image) (image )?detection|explain (the )?(detection|technology|model)"),
    ("accuracy", r"accura\w*|how good|reliable|trust|performance|f1|precision|recall|metric|test (set|result)"),
    ("model", r"which (model|architecture)|what model|resnet|efficientnet|mobilenet|architecture|deployed model|trained on|which dataset|what dataset|cifake|training data"),
    ("limits", r"limit\w*|wrong|mistake|fool|bypass|fail|can.t detect|not reliable"),
    ("formats", r"format|file type|size limit|jpg|png|how big|max(imum)? size"),
    ("privacy", r"privacy|stored|save[ds]? (my|the) (image|photo)|delete|keep my"),
    ("help", r"^\s*(hi|hello|hey|salam|assalam|good (morning|afternoon|evening))\b|what can you do|help|capabilit"),
]


def detect_intent(text: str) -> str:
    t = text.lower().strip()
    for name, pat in INTENTS:
        if re.search(pat, t):
            return name
    return "general"


SUGGEST_NO_IMAGE = ["How does AI image detection work?", "How accurate is the model?", "What can DeepLens detect, and what not?"]
SUGGEST_AFTER = ["Why is this image classified this way?", "What is the probability of it being real?", "What visual patterns might indicate manipulation?", "Analyze another image"]


def _no_image_msg() -> str:
    return "I haven't analysed an image in this chat yet, so I have no result to explain. Attach a JPG or PNG with the image button and I'll run it through the trained model."


def _rule_reply(intent: str, s: dict, mf: dict) -> str:
    c = s["last"]
    if intent == "thanks":
        return "You're welcome! Send another image any time, or ask how the detector works."
    if intent == "help":
        return ("Hi! I'm the DeepLens assistant. Attach an image and I'll run it through our trained PyTorch model, then explain the result in plain language. "
                "You can ask me why an image got its label, what the confidence means, where the model looked, how detection works, or what its limits are. "
                + ("" if mf["model_ready"] else "Note: the image model is not trained/loaded yet, so I can chat but can't classify images until it is."))
    if intent == "again":
        return "Sure - use the image button next to the message box (or drag an image into the chat) and I'll analyse it with the trained model."
    if intent == "tasks":
        return ("Supported: AI-generated image detection on the whole image (is it more consistent with real photographs or with generator output?). "
                "Not supported: face-swap / face-manipulation detection and detection of edits, splicing or inpainting - no model has been trained or validated for those, so I won't pretend to. "
                "Video analysis applies the image model to sampled frames and is not a validated video-deepfake detector.")
    if intent == "uncertain":
        return (("For your last image: " + c["uncertainty"]) if c and c["prediction"] == "UNCERTAIN" and c.get("uncertainty") else
                "UNCERTAIN means the evidence is not strong enough for a reliable call: either the calibrated score falls between the REAL and FAKE cut-offs (chosen on validation data to limit false alarms), "
                "or the image lies outside what the model was validated on (for example, much larger than the training images). It is deliberately not forced into REAL or FAKE.")
    if intent in ("why", "prob_real", "prob_fake", "confidence", "heatmap") and not c:
        return _no_image_msg()
    if intent == "why" and c["prediction"] == "UNCERTAIN":
        return "I did not classify it because " + (c.get("uncertainty") or "the evidence was insufficient") + f" (scores: REAL {_pct(c['real_probability'])}, FAKE {_pct(c['fake_probability'])})."
    if intent == "why":
        fo = c.get("gradcam_focus"); cls = c["prediction"]
        t = (f"The model labelled '{c['filename']}' as {cls} because its network produced P({cls}) = {_pct(c['confidence'])}, the larger of the two probabilities "
             f"(REAL {_pct(c['real_probability'])} vs FAKE {_pct(c['fake_probability'])}). It learned statistical differences between real photos and AI-generated images from its training data; "
             "it doesn't read metadata or know where the file came from.")
        if fo:
            t += f" The Grad-CAM map shows its strongest response in the {fo['region']} of the image ({fo['spread']} focus, about {fo['strong_area_percent']:.1f}% of the area strongly active). That shows where it looked, not proof of manipulation."
        return t
    if intent == "prob_real":
        return f"For '{c['filename']}' the model's P(REAL) is {_pct(c['real_probability'])} and P(FAKE) is {_pct(c['fake_probability'])}. These are softmax scores from the network, so they describe the model's confidence, not a verified probability of authenticity."
    if intent == "prob_fake":
        return f"For '{c['filename']}' the model's P(FAKE) is {_pct(c['fake_probability'])} (and P(REAL) {_pct(c['real_probability'])}). Softmax scores can be over-confident on images unlike the training data."
    if intent == "confidence":
        return (f"The confidence for '{c['filename']}' is {_pct(c['confidence'])} for {c['prediction']}. It's the model's own softmax output - not a guarantee. "
                + ("It's fairly close to 50/50, so I'd treat the label as uncertain." if c["confidence"] < 0.65 else "A high value means the model is sure, but models can be confidently wrong on new generators, heavy compression or edited photos."))
    if intent == "heatmap":
        fo = c.get("gradcam_focus")
        return ("Grad-CAM colours the regions that most influenced the prediction (red = strongest). " +
                (f"For this image the strongest response is in the {fo['region']} ({fo['spread']}, about {fo['strong_area_percent']:.1f}% of the area strongly active). " if fo else "") +
                "It explains model behaviour; it does not prove an image was edited or generated.")
    if intent == "patterns":
        t = ("People look for: unnatural skin or fabric texture, warped hands/teeth/text, inconsistent shadows and reflections, repeated or melted background details, "
             "odd edges where objects meet, and an overly smooth or 'plastic' look. Edited real photos can show cloning, mismatched noise or compression levels. ")
        t += "Our model does not detect these cues one by one - it learned statistical patterns from its training data - so none of them is a verdict. "
        if c and c.get("gradcam_focus"):
            t += f"For your last image its attention was strongest in the {c['gradcam_focus']['region']}."
        return t
    if intent == "how":
        return ("Detection works like this: your image is decoded, resized to the size the model was trained on, scaled to 0-1 and normalised, then turned into a tensor. "
                "A convolutional neural network (transfer-learned from ImageNet and fine-tuned on labelled REAL and AI-generated images) turns it into two scores; softmax converts them to P(REAL) and P(FAKE). "
                "The larger one is the label. Grad-CAM then highlights the regions that influenced it. It's a statistical estimate, so new generators or heavy edits can fool it.")
    if intent == "accuracy":
        return _metrics_sentence(mf) + (" Accuracy depends on how similar a new image is to the training data (generator, size, content, compression)." if mf["model_ready"] else " The model isn't trained/loaded yet.")
    if intent == "model":
        if not mf["model_ready"]:
            return "No trained model is loaded yet. Run the dataset download, preparation and training scripts (see the README), then restart the server."
        return (f"The deployed model is a {mf['architecture']} CNN with {mf['input_size']}x{mf['input_size']} input running on {mf['device']}"
                + (" and it was trained on SYNTHETIC smoke-test data only (not meaningful)." if mf["trained_on"] == "smoke_test" else ", trained on the prepared REAL/FAKE dataset.") + " " + _metrics_sentence(mf))
    if intent == "limits":
        return ("Key limits: the model only knows its training data (one dataset, one kind of generator, certain image sizes); new generators, screenshots, heavy JPEG compression, filters and edited real photos can fool it; "
                "and a high probability is not certainty. Use the result as a hint to investigate, never as proof.")
    if intent == "formats":
        return f"You can upload JPG, JPEG or PNG images up to {core.MAX_IMAGE_MB} MB (minimum 32x32 pixels). Empty, corrupt or mislabelled files are rejected with a clear message."
    if intent == "privacy":
        return "Uploaded images are processed in memory for the analysis and are not saved. The history keeps only metadata (label, probabilities, time); a downloadable report additionally keeps a small preview (max 320 px) for its PDF and is deleted after the retention period (30 days by default)."
    return ("I can analyse an image with our trained model and explain the result, or answer questions about AI image detection (how it works, confidence, Grad-CAM, limits, the dataset). "
            "Attach an image, or try one of the suggestions below.")


# ---------------------------------------------------------------------------------------------- main entry
def respond(message: str, file_bytes: bytes | None, filename: str | None, session_id: str | None) -> dict:
    message = (message or "").strip()[:MAX_MESSAGE]
    if not message and not file_bytes:
        raise ApiError("empty_message", "Type a message or attach an image.", 400)
    sid, s = _session(session_id)
    mf = model_facts()
    card, error = None, None
    user_text = message or f"[attached image: {filename}] Is this image real or fake?"
    s["turns"].append({"role": "user", "text": user_text})

    if file_bytes:
        try:
            res = image_service.analyze(file_bytes, filename, gradcam=True)             # the REAL trained model - or an ApiError
            _remember(s, res); card = card_from(res); intent = "analyze"
        except ApiError as e:                                                            # model missing/broken, bad file, ...
            error = {"code": e.code, "message": e.message}; intent = "analyze_failed"
    else:
        intent = detect_intent(message)

    # deterministic grounded text (always available)
    if intent == "analyze":
        base = _analysis_text(s["last"])
        extra = detect_intent(message) if message else None
        if extra and extra not in ("general", "again", "help", "thanks", "formats"):
            base += "\n\n" + _rule_reply(extra, s, mf)
    elif intent == "analyze_failed":
        if error["code"] in ("model_not_ready", "model_load_failed"):
            base = ("I couldn't analyse that image because the detection model isn't available right now, so I won't guess a result. "
                    f"Reason: {error['message']} General questions still work - ask me how detection works.")
        else:
            base = f"I couldn't analyse that file: {error['message']} Please attach a JPG or PNG image."
    else:
        base = _rule_reply(intent, s, mf)

    text, mode, llm_err = base, "rule_based", None
    if llm_configured() and intent != "analyze_failed" and not (intent in ("why", "prob_real", "prob_fake", "confidence", "heatmap") and not s["last"]):
        try:
            llm = _llm_call(s["turns"], _facts(s))
            if llm and grounded(llm, _facts(s)):
                text, mode = (_analysis_text(s["last"]) + "\n\n" + llm) if intent == "analyze" else llm, "llm"
            elif llm:
                llm_err = "LLM text contained numbers that are not in the verified model output and was discarded."
        except Exception as e:                                                            # network/HTTP/JSON -> grounded fallback
            llm_err = f"LLM unavailable ({type(e).__name__}); using the built-in assistant."
    s["turns"].append({"role": "assistant", "text": text}); del s["turns"][:-2 * MAX_TURNS]
    return {"session_id": sid, "reply": text, "intent": intent, "analysis": card, "error": error,
            "assistant": {"mode": mode, "llm_configured": llm_configured(), "note": llm_err},
            "model": {"ready": mf["model_ready"], "architecture": mf["architecture"], "warning": mf["warning"]},
            "suggestions": SUGGEST_AFTER if s["last"] else SUGGEST_NO_IMAGE}
