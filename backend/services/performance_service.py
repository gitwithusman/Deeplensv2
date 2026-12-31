"""Model-performance data from saved evaluation reports. Validation metrics exist for every run; TEST metrics exist ONLY for the
selected champion (evaluated once after selection). Everything is computed by scikit-learn at training time - nothing is hard-coded."""
from __future__ import annotations
import cv2, numpy as np
from sklearn.metrics import confusion_matrix
import config as core
from deeplens import tracking
from deeplens.info import best_info
from backend.utils.validators import ApiError
from backend.services import gradcam_service as gc


def _names() -> dict:
    try:
        df = tracking.runs_df()
        return {r["run_id"]: (r.get("tags.mlflow.runName") or r["run_id"][:8]) for _, r in df.iterrows()} if len(df) else {}
    except Exception:
        return {}


def _hist(h):
    return [{k: v[i] for k, v in h.items()} for i in range(len(next(iter(h.values()), [])))] if isinstance(h, dict) else list(h)


def metrics(run_id: str | None = None) -> dict:
    runs = tracking.evaluated_runs()
    if not runs:
        raise ApiError("no_evaluation", "No evaluation results yet. Train first: python scripts/prepare_dataset.py ; python scripts/tune.py", 404)
    names, best_id = _names(), (best_info() or {}).get("run_id")
    listing = [{"run_id": r["run_id"], "name": names.get(r["run_id"], r.get("eval", {}).get("name") or r["run_id"][:8]), "deployed": r["run_id"] == best_id,
                "val_metrics": r["eval"].get("val_metrics"), "test_metrics": r["eval"].get("test_metrics"), "data_kind": r["eval"].get("data_kind"),
                "arch": (r["eval"].get("params") or {}).get("arch"), "best_epoch": r["eval"].get("best_epoch"), "duration_s": r["eval"].get("duration_s")} for r in runs]
    chosen = next((r for r in runs if r["run_id"] == run_id), None) if run_id else next((r for r in runs if r["run_id"] == best_id), runs[0])
    if chosen is None:
        raise ApiError("run_not_found", "That run has no evaluation report.", 404)
    ev, d = chosen["eval"], chosen["dir"]
    yv, pv = np.asarray(ev["y_true"]), np.asarray(ev["p_fake"])
    sel = {"run_id": chosen["run_id"], "name": names.get(chosen["run_id"], chosen["run_id"][:8]), "deployed": chosen["run_id"] == best_id, "data_kind": ev.get("data_kind"),
           "params": ev.get("params"), "duration_s": ev.get("duration_s"), "best_epoch": ev.get("best_epoch"), "early_stopped": ev.get("early_stopped"), "history": _hist(ev["history"]),
           "validation": {"split": "validation split (used to choose hyper-parameters and the best checkpoint)", "n": int(len(yv)), "metrics": ev.get("val_metrics"),
                          "confusion_matrix": {"labels": core.CLASSES, "matrix": confusion_matrix(yv, (pv >= .5).astype(int), labels=[0, 1]).tolist()}, "roc": ev.get("roc"),
                          "report": (d / "classification_report_validation.txt").read_text() if (d / "classification_report_validation.txt").exists() else None},
           "test": None}
    if ev.get("test_metrics"):
        yt, pt = np.asarray(ev["test_y_true"]), np.asarray(ev["test_p_fake"])
        sel["test"] = {"split": "held-out TEST split (evaluated once, after model selection; never used to select anything)", "n": int(len(yt)), "metrics": ev["test_metrics"],
                       "confusion_matrix": {"labels": core.CLASSES, "matrix": confusion_matrix(yt, (pt >= .5).astype(int), labels=[0, 1]).tolist()}, "roc": ev.get("test_roc"),
                       "report": (d / "classification_report_test.txt").read_text() if (d / "classification_report_test.txt").exists() else None}
    sel["gradcam_samples"] = [{"name": f.stem, "image": gc.png_b64(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))} for f in sorted(d.glob("gradcam_*.png"))[:4]]
    return {"runs": listing, "selected": sel}
