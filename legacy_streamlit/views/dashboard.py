import pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st
import config
from deeplens import ui, tracking, history
from deeplens.info import model_status

ui.page_hero("CONTROL PANEL", "Dashboard", "Live overview of the analyses run on this installation and the deployed model. Every number comes from real analyses or real MLflow runs.")
rows = history.load(); hs = history.summary(rows); ms = model_status(); runs = tracking.runs_df()

side, main = st.columns([1, 4.2], gap="medium")
with side:
    st.markdown("<div class='dl-card'><h4>Quick access</h4></div>", unsafe_allow_html=True)
    with st.container(key="btn-d1"): st.page_link("views/image_scanner.py", label="Image Scanner")
    with st.container(key="btn-d2"): st.page_link("views/video_scanner.py", label="Video Scanner")
    with st.container(key="ghost-d3"): st.page_link("views/performance.py", label="Model Performance")
    with st.container(key="ghost-d4"): st.page_link("views/mlflow_page.py", label="MLflow Experiments")
    st.write("")
    st.markdown(f"<div class='dl-card'><h4>Model status</h4><p><b style='color:{'#34d399' if ms['ready'] else '#fb7185'}'>"
                f"{'● Available' if ms['ready'] else '● Not trained'}</b><br>{ms['version']}<br>Data: {ms['regime'] or '—'}</p></div>", unsafe_allow_html=True)
with main:
    latest = "—"
    if len(runs):
        r0 = runs.sort_values("start_time", ascending=False).iloc[0]; latest = str(r0.get("tags.mlflow.runName") or r0["run_id"][:8])
    ui.stats([(hs["images"], "Images analysed"), (hs["videos"], "Videos analysed"), (hs["real"], "REAL predictions"), (hs["fake"], "FAKE predictions")])
    st.write("")
    ui.stats([(hs["faces"] + hs["frames"], "Faces / frames analysed"), (ms["version"], "Model version"), (latest, "Latest MLflow run"),
              ("Available" if ms["ready"] else "Unavailable", "Model availability")])
    if not ms["ready"]: ui.warn("No trained checkpoint found — run <code>python scripts/run_experiments.py</code>.")
    else: ui.regime_banner(ms["regime"])

    if not rows:
        ui.note("No analyses recorded yet. Use the Image or Video Scanner — charts below fill in from your real analyses. (Nothing here is sample data.)")
    else:
        df = pd.DataFrame(rows); df["time"] = pd.to_datetime(df["time"])
        a, b = st.columns(2)
        f1 = px.pie(df, names="prediction", hole=.55, title="REAL vs FAKE predictions", color="prediction", color_discrete_map={"REAL": "#34d399", "FAKE": "#fb7185"})
        a.plotly_chart(ui.style_fig(f1, 330), use_container_width=True)
        f2 = px.pie(df, names="type", hole=.55, title="Image vs video analyses", color="type", color_discrete_map={"image": "#22d3ee", "video": "#8b5cf6"})
        b.plotly_chart(ui.style_fig(f2, 330), use_container_width=True)
        c, d = st.columns(2)
        fr_fake, fr_all = hs["fake_frames"], hs["frames"]
        if fr_all:
            f3 = go.Figure(go.Bar(x=["Flagged FAKE", "Flagged REAL"], y=[fr_fake, fr_all - fr_fake], marker_color=["#fb7185", "#34d399"]))
            f3.update_layout(title="Frame-level prediction distribution (all analysed video frames)"); c.plotly_chart(ui.style_fig(f3, 330), use_container_width=True)
        else:
            c.info("Frame-level distribution appears after a video has been analysed.")
        f4 = px.scatter(df, x="time", y="fake_prob", color="prediction", symbol="type", title="Recent analysis activity (P(FAKE))", range_y=[0, 1],
                        color_discrete_map={"REAL": "#34d399", "FAKE": "#fb7185"})
        f4.update_traces(marker=dict(size=11)); d.plotly_chart(ui.style_fig(f4, 330), use_container_width=True)
        ui.section("Recent activity")
        st.dataframe(df.sort_values("time", ascending=False).head(25)[["time", "type", "file", "prediction", "fake_prob", "faces", "frames", "duration_s", "model_version"]], use_container_width=True, hide_index=True)
        if st.button("Clear analysis history"):
            history.clear(); st.session_state["stats"] = {"images": 0, "videos": 0, "real": 0, "fake": 0, "log": []}; st.rerun()
        ui.note("History stores only metadata (file name, result, probability, time) in <code>data/history.jsonl</code> — never the uploaded media.")

    ui.section("Deployed model — held-out test metrics")
    t = ms["test"]
    if not t: ui.warn("No evaluation metrics yet. They appear after training (read from the saved evaluation report, never hard-coded).")
    else:
        for col, k in zip(st.columns(6), ["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]):
            col.metric(k.replace("_", " ").title(), ui.fmt(t.get(k)))
        st.caption(f"Run `{ms['run_id']}` · data regime: {ms['regime']}")
    if len(runs):
        ui.section("Experiment comparison", f"{len(runs)} runs in '{config.EXPERIMENT_NAME}'")
        cols = [c for c in ("metrics.val_f1", "metrics.test_f1", "metrics.test_accuracy", "metrics.test_roc_auc") if c in runs]
        if cols:
            d = runs[["tags.mlflow.runName"] + cols].melt("tags.mlflow.runName"); d["variable"] = d["variable"].str.replace("metrics.", "", regex=False)
            fig = px.bar(d, x="tags.mlflow.runName", y="value", color="variable", barmode="group", labels={"tags.mlflow.runName": "run", "value": "score"})
            st.plotly_chart(ui.style_fig(fig, 340), use_container_width=True)
