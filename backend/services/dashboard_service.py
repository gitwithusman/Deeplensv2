"""Dashboard numbers: dataset stats + persisted analysis metadata + real model/MLflow status. Nothing is fabricated."""
from __future__ import annotations
from deeplens import history, tracking
from deeplens.info import best_info
from backend.services import model_service, dataset_service, mlflow_service


def data(recent: int = 25) -> dict:
    rows = history.load(); s = history.summary(rows); ms = model_service.status(); info = best_info() or {}
    ds = dataset_service.inspect(deep=False); st = ds.get("stats") or {}
    df = tracking.runs_df(); latest = None; best_val = None
    if len(df):
        r = df.sort_values("start_time", ascending=False).iloc[0]
        latest = {"name": r.get("tags.mlflow.runName") or r["run_id"][:8], "run_id": r["run_id"], "status": r["status"]}
        if "metrics.best_val_f1" in df: best_val = float(df["metrics.best_val_f1"].max())
    ml = mlflow_service.status()
    return {"dataset": {"state": ds["state"], "data_kind": ds["data_kind"], "total": st.get("total_images", ds["totals"]["files"]), "real": st.get("real", ds["totals"]["real"]),
                        "fake": st.get("fake", ds["totals"]["fake"]), "per_split": st.get("per_split"), "rejected": (st.get("rejected") or {}).get("total")},
            "summary": {**s, "analysed_images": s["images"]}, "distribution": {"real": s["real"], "fake": s["fake"], "uncertain": s["uncertain"], "images": s["images"], "videos": s["videos"]},
            "recent": list(reversed(rows[-recent:])), "model": {k: ms.get(k) for k in ("ready", "architecture", "run_name", "run_id", "data_kind", "test_metrics", "message", "warning", "device", "source")},
            "experiments": {"count": int(len(df)), "latest": latest, "best_val_f1": best_val, "selected": info.get("name")},
            "mlflow": {"installed": ml["mlflow_installed"], "runs": ml["run_count"], "ui_reachable": ml["ui_reachable"], "ui_url": ml["ui_url"]},
            "note": "Analysis counts come from images analysed on this installation (metadata only). Dataset and experiment numbers come from the real files and MLflow runs."}
