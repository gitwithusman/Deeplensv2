import os, tempfile, time
import cv2, pandas as pd
import plotly.graph_objects as go
import streamlit as st
import config
from deeplens import ui, state, reports, validation, video, content, preprocessing as pp
from deeplens.info import ModelNotFoundError, best_info

ui.page_hero("VIDEO SCANNER", "Video Deepfake Scanner",
             f"MP4 / AVI / MOV · up to {config.MAX_VIDEO_MB} MB · up to {config.MAX_VIDEO_SECONDS} s. Frames are sampled, faces analysed per frame, and results aggregated.")
try:
    det = state.get_detector()
except ModelNotFoundError as e:
    ui.model_not_ready(str(e)); st.stop()
except Exception as e:
    ui.model_not_ready(f"The checkpoint could not be loaded: {e}"); st.stop()
ui.regime_banner((best_info() or {}).get("data_regime", "unknown"))

up = st.file_uploader("Drag and drop a video here", type=["mp4", "avi", "mov"], help=f"Max {config.MAX_VIDEO_MB} MB, {config.MAX_VIDEO_SECONDS} s")
c1, c2 = st.columns(2)
every = c1.slider("Sample one frame every N seconds", 0.25, 5.0, 1.0, 0.25)
maxf = c2.slider("Maximum frames to analyse", 5, config.MAX_FRAMES, min(30, config.MAX_FRAMES))
with st.expander("How are missing and multiple faces handled?"):
    st.markdown("- Only frames in which a face is detected are scored; frames **without a face are skipped** and counted separately.\n"
                "- If a frame contains **several faces, the largest one is analysed**; such frames are counted and reported.\n"
                "- The video score is the **mean FAKE probability** of the scored frames (threshold 0.5); the share of frames individually flagged FAKE is shown too.\n"
                "- If **no** frame contains a usable face, **no video-level prediction is produced**.")
if not up:
    ui.cards([("upload", "Upload", "Validated for type, size, length and readable metadata."), ("layers", "Sample", "Seek-based frame extraction — never loads the whole file."),
              ("gauge", "Aggregate", "Frame scores → documented video-level estimate and timeline.")], 250)
    st.stop()

tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1].lower()); tmp.write(up.getbuffer()); tmp.close()
try:
    try:
        validation.validate_video(up.name, tmp.name); meta = video.video_metadata(tmp.name)
    except (validation.ValidationError, ValueError) as e:
        ui.error(str(e)); st.stop()
    a, b = st.columns([1.2, 1])
    with a: st.video(up)
    with b:
        st.markdown(f'<div class="dl-meta" style="margin:0"><div><b>File</b><span>{up.name}</span></div><div><b>Duration</b><span>{meta["duration_s"]} s</span></div>'
                    f'<div><b>Frame rate</b><span>{meta["fps"]} fps</span></div><div><b>Resolution</b><span>{meta["width"]} × {meta["height"]}</span></div>'
                    f'<div><b>Frames</b><span>{meta["frames"]}</span></div><div><b>Size</b><span>{up.size/1024/1024:.1f} MB</span></div></div>', unsafe_allow_html=True)
        st.write(""); go_btn = st.button("🔍 Analyze video", use_container_width=True)
        planned = min(maxf, int(meta["duration_s"] / every) + 1)
        st.caption(f"Up to ~{planned} frames will be sampled.")
    if go_btn:
        rows, thumbs, t0 = [], {}, time.perf_counter()
        bar = st.progress(0.0, text="Extracting frames…")
        try:
            for k, (idx, ts, frame) in enumerate(video.iter_frames(tmp.name, every, maxf)):
                bar.progress(min(1.0, (k + 1) / max(planned, 1)), text=f"Analysing frame {k + 1} · t = {ts:.1f}s")
                face, box, nf = pp.detect_face_info(frame)
                if face is None:
                    rows.append({"frame": idx, "time_s": round(ts, 2), "face": False, "n_faces": 0, "fake_prob": None, "label": "NO FACE"}); continue
                rgb = pp.bgr_to_rgb(pp.resize_face(face)); p = det.predict_face(rgb, with_cam=False)
                rows.append({"frame": idx, "time_s": round(ts, 2), "face": True, "n_faces": nf, "fake_prob": round(p.fake_prob, 4), "label": p.label}); thumbs[idx] = rgb
        except Exception as e:
            ui.error(f"Video analysis failed: {e}"); st.stop()
        finally:
            bar.empty()
        secs = time.perf_counter() - t0; scored = [r for r in rows if r["face"]]
        if not scored:
            ui.warn("No faces were detected in the sampled frames, so <b>no video-level prediction</b> can be made. Try a clearer, front-facing video or a smaller sampling interval."); st.stop()
        agg = video.aggregate([r["fake_prob"] for r in scored]); fs = video.face_stats(rows)
        state.record("video", agg["label"], up.name, agg["fake_prob"], faces=fs["frames_with_face"], frames=agg["n_frames"], duration_s=secs,
                     fake_frames=sum(1 for r in scored if r["fake_prob"] >= 0.5))
        st.session_state["last_video"] = (up.name, up.size, agg, rows, thumbs, {"every_n_seconds": every, "max_frames": maxf}, {"face_stats": fs, "metadata": meta, "seconds": round(secs, 2)})
finally:
    if os.path.exists(tmp.name): os.unlink(tmp.name)

cur = st.session_state.get("last_video")
if cur and cur[0] == up.name and cur[1] == up.size:
    name, _, agg, rows, thumbs, params, extra = cur; fs = extra["face_stats"]
    st.write("")
    ui.result_panel(agg["label"], agg["real_prob"], agg["fake_prob"], "VIDEO-LEVEL ESTIMATE — NOT FORENSIC PROOF",
                    "Mean of frame-level FAKE probabilities (threshold 0.5). Frame-level evidence may not describe the whole video.",
                    {"Model version": config.MODEL_VERSION, "Frames analysed": agg["n_frames"], "Frames flagged FAKE": f"{agg['fake_frame_ratio']:.0%}",
                     "Frames without face": fs["frames_without_face"], "Frames with multiple faces": fs["frames_with_multiple_faces"], "Processing": f"{extra['seconds']} s"})
    df = pd.DataFrame(rows); sc = df[df.face]
    ui.section("Prediction timeline")
    fig = go.Figure(go.Scatter(x=sc.time_s, y=sc.fake_prob, mode="lines+markers", line=dict(color="#22d3ee", width=2),
                               marker=dict(size=10, color=["#fb7185" if p >= .5 else "#34d399" for p in sc.fake_prob], line=dict(width=1, color="#050b18")), name="P(FAKE)"))
    nf = df[~df.face]
    if len(nf): fig.add_trace(go.Scatter(x=nf.time_s, y=[0.02] * len(nf), mode="markers", marker=dict(symbol="x", size=9, color="#f59e0b"), name="No face"))
    fig.add_hline(y=0.5, line_dash="dash", line_color="#f59e0b", annotation_text="threshold 0.5")
    fig.update_layout(xaxis_title="Time (s)", yaxis_title="P(FAKE)", yaxis_range=[0, 1])
    st.plotly_chart(ui.style_fig(fig, 360), use_container_width=True)
    ui.section("Representative frames", "Lowest and highest FAKE-probability frames.")
    ordered = sc.sort_values("fake_prob"); picks = list(dict.fromkeys(list(ordered.head(2).frame) + list(ordered.tail(2).frame)))
    for col, f in zip(st.columns(len(picks)), picks):
        r = df[df.frame == f].iloc[0]; col.image(thumbs[f], caption=f"t={r.time_s}s · {r.label} ({r.fake_prob:.2f})", use_container_width=True)
    with st.expander("Frame-by-frame predictions"): st.dataframe(df, use_container_width=True)
    ui.note("Grad-CAM is generated for single images in the Image Scanner to keep video analysis fast.")
    rep = reports.video_dict(name, agg, rows, params, extra)
    x1, x2, _ = st.columns([1, 1, 2])
    x1.download_button("⬇️ Report (JSON)", reports.video_report(name, agg, rows, params, extra), file_name=f"deeplens_{name}.json", mime="application/json", use_container_width=True)
    x2.download_button("⬇️ Report (TXT)", reports.to_text(rep), file_name=f"deeplens_{name}.txt", mime="text/plain", use_container_width=True)
