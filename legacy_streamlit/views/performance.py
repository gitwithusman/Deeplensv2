import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
from sklearn.metrics import confusion_matrix
import streamlit as st
import config
from deeplens import ui, tracking, content

ui.page_hero("EVALUATION", "Model Performance", "Metrics are computed with scikit-learn from real model outputs on a held-out test split grouped by source video. Nothing is hard-coded.")
runs = tracking.evaluated_runs()
if not runs:
    ui.warn("No evaluation results found yet. Train the model first: <code>python scripts/run_experiments.py</code>"); st.stop()

names = {}
try:
    df_runs = tracking.runs_df()
    names = {r["run_id"]: (r.get("tags.mlflow.runName") or r["run_id"][:8]) for _, r in df_runs.iterrows()} if len(df_runs) else {}
except Exception:
    pass
from deeplens.info import best_info
best_id = (best_info() or {}).get("run_id")
labels = {r["run_id"]: f"{names.get(r['run_id'], r['run_id'][:8])}{'  ★ deployed' if r['run_id'] == best_id else ''}" for r in runs}
default = next((i for i, r in enumerate(runs) if r["run_id"] == best_id), 0)
sel = st.selectbox("Evaluation run", [r["run_id"] for r in runs], index=default, format_func=lambda i: labels[i])
cur = next(r for r in runs if r["run_id"] == sel); ev, d = cur["eval"], cur["dir"]
ui.regime_banner(ev.get("data_regime"))
y, p = np.asarray(ev["y_true"]), np.asarray(ev["p_fake"]); tm = ev["test_metrics"]
st.caption(f"Evaluation set: held-out TEST split · {len(y)} face images ({int((y == 0).sum())} REAL / {int((y == 1).sum())} FAKE) · run `{sel}` · "
           f"data regime: {ev.get('data_regime')} · trained {ev.get('duration_s', 0):.0f}s")

info = {"accuracy": "Share of all test images classified correctly. Misleading if classes are imbalanced.",
        "precision": "Of the images predicted FAKE, how many really were FAKE. Low precision = many false alarms.",
        "recall": "Of the truly FAKE images, how many were found. Low recall = fakes slip through.",
        "f1": "Harmonic mean of precision and recall; one number balancing false alarms and misses.",
        "roc_auc": "Probability that a random FAKE scores higher than a random REAL, across all thresholds (0.5 = chance, 1 = perfect).",
        "log_loss": "Penalises confident wrong answers; lower is better. Measures the quality of the probabilities themselves."}
for col, k in zip(st.columns(6), info):
    col.metric(k.replace("_", " ").title(), ui.fmt(tm.get(k)), help=info[k])
with st.expander("What do these metrics mean and why do they matter?"):
    for k, v in info.items(): st.markdown(f"**{k.replace('_', ' ').title()}** — {v}")

a, b = st.columns(2)
cm = confusion_matrix(y, (p >= .5).astype(int), labels=[0, 1])
fig = go.Figure(go.Heatmap(z=cm, x=["Pred REAL", "Pred FAKE"], y=["Actual REAL", "Actual FAKE"], colorscale=[[0, "#0a1630"], [1, "#22d3ee"]], showscale=False,
                           text=cm, texttemplate="%{text}", textfont=dict(size=22)))
fig.update_layout(title="Confusion matrix (test set)", yaxis_autorange="reversed"); a.plotly_chart(ui.style_fig(fig, 360), use_container_width=True)
if ev.get("roc"):
    f = go.Figure(go.Scatter(x=ev["roc"]["fpr"], y=ev["roc"]["tpr"], name="ROC", line=dict(color="#22d3ee", width=3), fill="tozeroy", fillcolor="rgba(34,211,238,.10)"))
    f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#6b84ad"))
    f.update_layout(title=f"ROC curve (AUC = {ui.fmt(tm.get('roc_auc'))})", xaxis_title="False positive rate", yaxis_title="True positive rate"); b.plotly_chart(ui.style_fig(f, 360), use_container_width=True)
else:
    b.info("ROC curve needs both classes in the test set.")

h = pd.DataFrame(ev["history"]); h["epoch"] = range(1, len(h) + 1)
c, e = st.columns(2)
c.plotly_chart(ui.style_fig(px.line(h, x="epoch", y=["train_loss", "val_loss"], markers=True, title="Training vs validation loss"), 330), use_container_width=True)
e.plotly_chart(ui.style_fig(px.line(h, x="epoch", y=["train_acc", "val_acc"], markers=True, title="Training vs validation accuracy"), 330), use_container_width=True)
st.caption("A widening gap between training and validation loss suggests overfitting; both staying high suggests underfitting.")

if (d / "classification_report.txt").exists():
    ui.section("Classification report"); st.code((d / "classification_report.txt").read_text())

ui.section("Grad-CAM samples", "Original face | heatmap overlay, from the test split.")
imgs = sorted(d.glob("gradcam_*.png"))[:4]
if imgs:
    for col, pth in zip(st.columns(2), imgs[:2]): col.image(str(pth), caption=pth.stem, use_container_width=True)
    for col, pth in zip(st.columns(2), imgs[2:4]): col.image(str(pth), caption=pth.stem, use_container_width=True)
    ui.note(content.GRADCAM_NOTE)
else:
    st.info("No Grad-CAM sample images were saved for this run.")

ui.section("Model comparison", "All runs that have saved evaluation reports.")
if len(runs) > 1:
    comp = pd.DataFrame([{"run": names.get(r["run_id"], r["run_id"][:8]), **{k: r["eval"]["test_metrics"].get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")}} for r in runs])
    m = comp.melt("run"); m = m[m.variable != "log_loss"]
    st.plotly_chart(ui.style_fig(px.bar(m, x="run", y="value", color="variable", barmode="group", title="Test metrics by run"), 360), use_container_width=True)
    st.dataframe(comp, use_container_width=True, hide_index=True)
else:
    st.info("Only one evaluated run exists. Run all three experiments to compare models.")
