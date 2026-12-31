"""Best-model selection and loading through MLflow (with a local-checkpoint fallback).

select_best_run()   -> the run with the highest VALIDATION F1 (tie: lower validation loss)   [never the test set]
promote(result)     -> registers that run's logged model as  models:/DeepLens-Detector@champion  + copies models/best_model.pt
load_champion()     -> loads the logged MLflow model (registry alias -> run URI -> local checkpoint), returns (model, meta, source)
"""
from __future__ import annotations
import json, logging, os, shutil
import config
from . import tracking

log = logging.getLogger("deeplens.registry")


def select_best_run() -> dict | None:
    """Pick the best run from MLflow by validation F1 (ties: validation loss)."""
    df = tracking.runs_df()
    if df.empty or "metrics.best_val_f1" not in df:
        return None
    df = df[df["status"] == "FINISHED"].dropna(subset=["metrics.best_val_f1"])
    if df.empty:
        return None
    df = df.assign(_l=df.get("metrics.best_val_loss", 9e9)).sort_values(["metrics.best_val_f1", "_l"], ascending=[False, True])
    r = df.iloc[0]
    return {"run_id": r["run_id"], "name": r.get("tags.mlflow.runName"), "val_f1": float(r["metrics.best_val_f1"]), "val_loss": float(r["_l"])}


def promote(res: dict) -> dict:
    """Make `res` (a train() result) the deployed model: local checkpoint + MLflow registry alias + metadata files."""
    import mlflow
    from mlflow.tracking import MlflowClient
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(res["ckpt"], config.BEST_CKPT)
    meta = json.loads((config.REPORTS_DIR / res["run_id"] / "model_config.json").read_text())
    info = {"run_id": res["run_id"], "name": res["name"], "val_f1": res["val_f1"], "val_loss": res["val_loss"], "test": None, "data_kind": meta.get("data_kind"),
            "model_version": config.MODEL_VERSION, "arch": meta["arch"], "selection_rule": "highest validation F1, ties -> lowest validation loss (test split not used)"}
    (config.MODELS_DIR / "best_info.json").write_text(json.dumps(info, indent=2))
    (config.MODELS_DIR / "model_config.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2, default=str))
    try:
        mlflow.set_tracking_uri(config.TRACKING_URI); client = MlflowClient()
        mv = mlflow.register_model(f"runs:/{res['run_id']}/model", config.REGISTERED_MODEL)
        client.set_registered_model_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS, mv.version)
        client.set_tag(res["run_id"], "selected_best", "true")
        info["registered_version"] = mv.version
        (config.MODELS_DIR / "best_info.json").write_text(json.dumps(info, indent=2))
        log.info("Registered %s v%s as @%s", config.REGISTERED_MODEL, mv.version, config.CHAMPION_ALIAS)
    except Exception as e:                                   # registry is a convenience; the checkpoint still works
        log.warning("MLflow registry step failed: %s", e)
    return info


def _meta_for(run_id: str) -> dict:
    """Model metadata: the local reports/<run>/model_config.json (kept up to date by calibrate()) first, then the MLflow artifact copy."""
    f = config.REPORTS_DIR / run_id / "model_config.json"
    if f.exists():
        return json.loads(f.read_text())
    import mlflow
    try:
        return json.loads(open(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="evaluation/model_config.json")).read())
    except Exception:
        return {}


def calibrate(run_id: str, max_fpr: float = 0.05, max_fnr: float = 0.05, domain: dict | None = None, resize_mode: str = "center_crop") -> dict:
    """Fit the decision policy of a trained run on its VALIDATION split only (test data is never read here):
    test-time-augmentation yes/no, temperature scaling, REAL/FAKE/UNCERTAIN thresholds. Stored with the model (reports/<run>/model_config.json,
    models/model_config.json when it is the deployed run, and as an MLflow artifact) so inference uses exactly what was validated."""
    import numpy as np
    import torch
    from . import dataset as ds, evaluate as ev, train as tr
    model, meta = load_logged_model(run_id, torch.device("cpu")); model.eval()
    size = int(meta["img_size"]); df = ds.load_splits()
    loaders = ds.make_loaders(df, 128, size, 0.0, "none", 0, config.SEED)
    y, z0 = tr.predict_logits(model, loaders["val"], torch.device("cpu"))
    zf = []
    with torch.inference_mode():
        for x, _ in loaders["val"]:
            o = model(torch.flip(x, dims=[3])); zf.append((o[:, 1] - o[:, 0]).numpy())
    zf = np.concatenate(zf); z_tta = (z0 + zf) / 2
    nll = lambda z: float(ev.full_metrics(y, ev.apply_temperature(z, ev.fit_temperature(z, y)))["log_loss"])
    use_tta = nll(z_tta) < nll(z0) * 0.995                               # keep TTA only if it measurably improves validation log-loss
    z = z_tta if use_tta else z0; T = ev.fit_temperature(z, y)
    p_raw, p_cal = ev.apply_temperature(z, 1.0), ev.apply_temperature(z, T)
    th = ev.select_thresholds(y, p_cal, max_fpr, max_fnr)
    before, after = ev.full_metrics(y, p_raw), ev.full_metrics(y, p_cal)
    meta.update({"calibration": {"method": "temperature scaling (binary logit difference)", "temperature": round(T, 4), "fit_on": "validation split", "n": int(len(y)),
                                 "ece_before": before["ece"], "ece_after": after["ece"], "brier_before": before["brier"], "brier_after": after["brier"],
                                 "log_loss_before": before["log_loss"], "log_loss_after": after["log_loss"]},
                 "decision": th, "tta": bool(use_tta), "resize_mode": resize_mode, "domain": domain or meta.get("domain") or {}})
    f = config.REPORTS_DIR / run_id / "model_config.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(meta, indent=2, default=str))
    top = config.MODELS_DIR / "model_config.json"; info = config.MODELS_DIR / "best_info.json"
    if top.exists() and info.exists() and json.loads(info.read_text()).get("run_id") == run_id:
        top.write_text(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=2, default=str))
    try:                                                                  # tags (not params): params are immutable, and a policy may be refitted
        from mlflow.tracking import MlflowClient
        import mlflow
        mlflow.set_tracking_uri(config.TRACKING_URI); cl = MlflowClient()
        cl.log_artifact(run_id, str(f), artifact_path="evaluation")
        for k, v in {"calibration_temperature": round(T, 4), "t_real": th["t_real"], "t_fake": th["t_fake"], "tta": bool(use_tta), "max_fpr": max_fpr, "max_fnr": max_fnr}.items():
            cl.set_tag(run_id, f"deeplens.policy.{k}", str(v))
        cl.set_terminated(run_id, "FINISHED")
    except Exception as e:
        log.warning("MLflow update skipped: %s", str(e)[:100])
    return meta


def load_logged_model(run_id: str, device=None):
    """Load the MLflow-logged model of `run_id` (runs:/<id>/model) and return (model, meta)."""
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model", map_location=device or config.DEVICE)
    return model.to(device or config.DEVICE).eval(), _meta_for(run_id)


def load_champion(device=None, source: str | None = None):
    """Returns (model, meta, source_description). Order: registry alias -> best run in MLflow -> local checkpoint."""
    source = source or os.environ.get("DEEPLENS_MODEL_SOURCE", "auto")
    dev = device or config.DEVICE
    if source in ("auto", "mlflow") and tracking.available() and config.MLFLOW_DB.exists():
        import mlflow
        from mlflow.tracking import MlflowClient
        try:
            mlflow.set_tracking_uri(config.TRACKING_URI)
            mv = MlflowClient().get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
            m, meta = load_logged_model(mv.run_id, dev)
            return m, meta, f"mlflow registry: models:/{config.REGISTERED_MODEL}@{config.CHAMPION_ALIAS} (v{mv.version}, run {mv.run_id[:8]})"
        except Exception as e:
            log.info("Registry alias unavailable (%s); trying best run", str(e)[:80])
            try:
                best = select_best_run()
                if best:
                    m, meta = load_logged_model(best["run_id"], dev)
                    return m, meta, f"mlflow run: runs:/{best['run_id'][:8]}/model (best validation F1)"
            except Exception as e2:
                log.warning("MLflow model load failed (%s)", str(e2)[:120])
        if source == "mlflow":
            raise FileNotFoundError("No loadable MLflow model found. Train first: python scripts/tune.py")
    from .model import load_checkpoint
    if not config.BEST_CKPT.exists():
        raise FileNotFoundError("No trained model found. Run: python scripts/tune.py")
    m, meta = load_checkpoint(config.BEST_CKPT, dev)
    return m, meta, "local checkpoint: models/best_model.pt"
