import pandas as pd, plotly.express as px
import streamlit as st
import config
from deeplens import ui, tracking

ui.page_hero("EXPERIMENT TRACKING", "MLflow Experiments", f"Experiment “{config.EXPERIMENT_NAME}” — every training run, its hyper-parameters, metrics and artifacts, read from the real MLflow store.")
runs = tracking.runs_df()
st.markdown(f"<div class='dl-note'>Tracking store: <code>{config.MLFLOW_DB.name}</code> (SQLite) · artifacts: <code>{config.MLRUNS_DIR.name}/</code></div>", unsafe_allow_html=True)
if runs.empty:
    ui.warn("No MLflow runs found. Nothing is shown until you train — run <code>python scripts/run_experiments.py</code> (three independent experiments).")
else:
    n_ok = int((runs["status"] == "FINISHED").sum())
    best = runs.iloc[0]
    ui.stats([(len(runs), "Runs"), (n_ok, "Finished"), (str(best.get("tags.mlflow.runName")), "Best run (val F1)"), (ui.fmt(best.get("metrics.val_f1")), "Best val F1")])
    if len(runs) < 3: ui.warn(f"Only {len(runs)} run(s) found — the project requires at least three independent experiments.")
    ui.regime_banner(best.get("tags.data_regime"))
    ui.section("Runs")
    for _, r in runs.iterrows():
        rid, nm = r["run_id"], r.get("tags.mlflow.runName") or r["run_id"][:8]
        star = "  ★ best" if rid == best["run_id"] else ""
        with st.expander(f"{nm}{star} — {r['status']} — val F1 {ui.fmt(r.get('metrics.val_f1'))}", expanded=(rid == best["run_id"])):
            a, b, c = st.columns(3)
            P = {k[7:]: v for k, v in r.items() if k.startswith("params.") and pd.notna(v)}
            M = {k[8:]: v for k, v in r.items() if k.startswith("metrics.") and pd.notna(v)}
            a.markdown("**Run**"); a.code(f"run_id : {rid}\nstatus : {r['status']}\nstarted: {r['start_time']:%Y-%m-%d %H:%M}\nregime : {r.get('tags.data_regime')}")
            b.markdown("**Hyper-parameters**"); b.json(P)
            c.markdown("**Metrics (final)**"); c.json({k: round(float(v), 4) for k, v in M.items()})
            arts = tracking.list_artifacts(rid)
            if arts: st.caption("Artifacts: " + " · ".join(f"`{x['path']}`" for x in arts))
            ev = tracking.list_artifacts(rid, "evaluation")
            if ev: st.caption("evaluation/: " + ", ".join(x["path"].split("/")[-1] for x in ev))
    ui.section("Experiment comparison")
    cols = [c for c in runs.columns if c.startswith("metrics.") and (c.startswith("metrics.test_") or c in ("metrics.val_f1", "metrics.training_duration_s"))]
    sel = st.multiselect("Metrics to compare", cols, default=[c for c in ("metrics.val_f1", "metrics.test_f1", "metrics.test_accuracy") if c in cols], format_func=lambda c: c[8:])
    if sel:
        d = runs[["tags.mlflow.runName"] + sel].melt("tags.mlflow.runName"); d["variable"] = d["variable"].str[8:]
        st.plotly_chart(ui.style_fig(px.bar(d, x="tags.mlflow.runName", y="value", color="variable", barmode="group", labels={"tags.mlflow.runName": "run"}), 380), use_container_width=True)
    k = st.selectbox("Per-epoch curve", ["val_loss", "train_loss", "val_accuracy", "train_accuracy", "val_f1"])
    curves = []
    for _, r in runs.iterrows():
        for step, v in tracking.metric_history(r["run_id"], k): curves.append({"run": r.get("tags.mlflow.runName") or r["run_id"][:8], "epoch": step + 1, k: v})
    if curves: st.plotly_chart(ui.style_fig(px.line(pd.DataFrame(curves), x="epoch", y=k, color="run", markers=True), 340), use_container_width=True)
    with st.expander("Full runs table"):
        show = runs[["run_id", "tags.mlflow.runName", "status"] + [c for c in runs.columns if c.startswith(("params.", "metrics."))]].copy()
        show.columns = [c.replace("params.", "p:").replace("metrics.", "m:").replace("tags.mlflow.", "") for c in show.columns]; st.dataframe(show, use_container_width=True)

ui.section("Open the MLflow UI", "The full MLflow interface (artifact browser, parallel coordinates, model registry) runs as a separate local server.")
st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000", language="powershell")
st.link_button("Open " + config.MLFLOW_UI_URL, config.MLFLOW_UI_URL)
