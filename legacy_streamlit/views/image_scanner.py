import hashlib, time
from datetime import datetime
import cv2, numpy as np
import streamlit as st
import config
from deeplens import ui, state, reports, validation, content, preprocessing as pp
from deeplens.gradcam import overlay
from deeplens.info import ModelNotFoundError, best_info

ui.page_hero("IMAGE SCANNER", "Image Deepfake Scanner",
             "Upload a facial image (JPG, JPEG, PNG). DeepLens detects and crops the face, classifies it with EfficientNet-B0 and explains the result with Grad-CAM.")
try:
    det = state.get_detector()
except ModelNotFoundError as e:
    ui.model_not_ready(str(e)); st.stop()
except Exception as e:
    ui.model_not_ready(f"The checkpoint could not be loaded: {e}"); st.stop()
ui.regime_banner((best_info() or {}).get("data_regime", "unknown"))

up = st.file_uploader("Drag and drop a face image here", type=["jpg", "jpeg", "png"], help=f"Max {config.MAX_IMAGE_MB} MB")
if not up:
    L, R = st.columns([1, 1], vertical_alignment="center")
    with L:
        ui.cards([("upload", "1 · Upload", "JPG / JPEG / PNG up to %d MB." % config.MAX_IMAGE_MB), ("scan", "2 · Detect", "The largest face is cropped to 224 × 224."),
                  ("flame", "3 · Explain", "Probabilities plus a Grad-CAM heatmap.")], 200)
    with R: ui.scan_visual()
    st.stop()

data = up.getvalue(); key = hashlib.sha1(data).hexdigest()
try:
    validation.validate_image(up.name, data)
    bgr = pp.decode_image_bytes(data)
except (validation.ValidationError, ValueError) as e:
    ui.error(str(e)); st.stop()

h, w = bgr.shape[:2]
c1, c2 = st.columns([1, 1.2], vertical_alignment="top")
with c1:
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Preview", use_container_width=True)
with c2:
    st.markdown(f'<div class="dl-meta" style="margin:0"><div><b>File</b><span>{up.name}</span></div><div><b>Dimensions</b><span>{w} × {h} px</span></div>'
                f'<div><b>Size</b><span>{len(data)/1024:.1f} KB</span></div><div><b>Format</b><span>{up.name.rsplit(".",1)[-1].upper()}</span></div></div>', unsafe_allow_html=True)
    st.write("")
    go = st.button("🔍 Analyze image", use_container_width=True)

if go:
    with st.status("Running DeepLens analysis…", expanded=True) as status:
        t0 = time.perf_counter()
        try:
            st.write("① Validating and decoding image…"); time.sleep(.15)
            st.write("② Detecting and cropping the face…")
            face, box, n_faces = pp.detect_face_info(bgr)
            if face is None:
                raise ValueError("No face detected. Please upload a clear, front-facing photo of a face. No prediction was made.")
            rgb = pp.bgr_to_rgb(pp.resize_face(face))
            st.write("③ EfficientNet-B0 inference + Grad-CAM…")
            pred = det.predict_face(rgb, with_cam=True, box=box)
            secs = time.perf_counter() - t0
            status.update(label="Analysis complete", state="complete", expanded=False)
        except ValueError as e:
            status.update(label="Analysis stopped", state="error"); ui.error(str(e)); st.stop()
        except Exception as e:
            status.update(label="Analysis failed", state="error"); ui.error(f"Unexpected error: {e}"); st.stop()
    meta = {"width": w, "height": h, "size_kb": round(len(data) / 1024, 1), "seconds": round(secs, 2), "n_faces": n_faces,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    state.record("image", pred.label, up.name, pred.fake_prob, faces=1, duration_s=secs)
    st.session_state["last_image"] = (key, up.name, pred, meta, bgr.copy())

cur = st.session_state.get("last_image")
if cur and cur[0] == key:
    _, name, pred, meta, src = cur
    st.write("")
    ui.result_panel(pred.label, pred.real_prob, pred.fake_prob, "MODEL ESTIMATE — NOT FORENSIC PROOF",
                    "These percentages are the model's confidence scores, not guaranteed certainty about authenticity.",
                    {"Model version": config.MODEL_VERSION, "Analysed": meta["time"], "Face detection": f"Detected ({meta['n_faces']} found, largest used)",
                     "Processing": f"{meta['seconds']} s", "Input to model": "224 × 224 face crop"})
    ui.section("Grad-CAM explanation", "Where the model looked when producing its prediction.")
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * pred.cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    boxed = cv2.cvtColor(src, cv2.COLOR_BGR2RGB).copy()
    x, y, bw, bh = pred.box; cv2.rectangle(boxed, (x, y), (x + bw, y + bh), (34, 211, 238), max(2, w // 200))
    a, b, c, d = st.columns(4)
    a.image(boxed, caption="Detected face region", use_container_width=True); b.image(pred.face_rgb, caption="Original face (224×224)", use_container_width=True)
    c.image(heat, caption="Grad-CAM heatmap", use_container_width=True); d.image(pred.overlay, caption="Heatmap overlay", use_container_width=True)
    ui.note(content.GRADCAM_NOTE)
    rep = reports.image_dict(name, pred, meta)
    x1, x2, _ = st.columns([1, 1, 2])
    x1.download_button("⬇️ Report (JSON)", reports.image_report(name, pred, meta), file_name=f"deeplens_{name}.json", mime="application/json", use_container_width=True)
    x2.download_button("⬇️ Report (TXT)", reports.to_text(rep), file_name=f"deeplens_{name}.txt", mime="text/plain", use_container_width=True)
