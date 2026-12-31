"""Hyper-parameter search, validation-based model selection and the ONE final test evaluation.

Search space (rationale in docs/PYTORCH_TRAINING.md):
  arch          mobilenet_v3_small | resnet18 | efficientnet_b0   speed/size/accuracy trade-off on CPU
  lr            1e-3, 3e-4, 1e-4                                    log-spaced around the usual Adam(W) sweet spot
  batch_size    16, 32, 64                                          small enough for CPU memory, large enough for stable BN statistics
  optimizer     adam | adamw | sgd(momentum 0.9, nesterov)          adaptive vs. decoupled-decay vs. classic
  weight_decay  0, 1e-4, 1e-2                                       none / mild / strong L2 regularisation
  dropout       0.2, 0.5                                            light vs. heavy regularisation of the head
"""
from __future__ import annotations
import itertools, json, random
from datetime import datetime
import numpy as np
import config
from . import registry, tracking, evaluate as ev

SPACE = {"arch": ["mobilenet_v3_small", "resnet18", "efficientnet_b0"], "lr": [1e-3, 3e-4, 1e-4], "batch_size": [16, 32, 64],
         "optimizer": ["adam", "adamw", "sgd"], "weight_decay": [0.0, 1e-4, 1e-2], "dropout": [0.2, 0.5]}

PRESETS = [dict(name="baseline-resnet18", arch="resnet18", lr=3e-4, batch_size=32, optimizer="adamw", weight_decay=1e-4, dropout=0.3),
           dict(name="light-mobilenet", arch="mobilenet_v3_small", lr=1e-3, batch_size=32, optimizer="adam", weight_decay=0.0, dropout=0.2),
           dict(name="large-efficientnet", arch="efficientnet_b0", lr=1e-4, batch_size=32, optimizer="adamw", weight_decay=1e-2, dropout=0.5)]


def sample_configs(n: int, seed: int = config.SEED, space: dict | None = None) -> list[dict]:
    """Seeded random search without repeats (reproducible: same seed -> same configurations)."""
    space = space or SPACE; rng = random.Random(seed)
    grid = list(itertools.product(*space.values())); rng.shuffle(grid)
    return [{"name": f"trial-{i+1:02d}", **dict(zip(space.keys(), combo))} for i, combo in enumerate(grid[:n])]


def hyperparameter_effects(results: list[dict]) -> dict:
    """Mean validation F1 for every value of every hyper-parameter (a simple, honest ablation over the executed runs)."""
    eff = {}
    for hp in SPACE:
        vals = {}
        for r in results:
            vals.setdefault(r["cfg"][hp], []).append(r["val_f1"])
        eff[hp] = {str(k): {"mean_val_f1": float(np.mean(v)), "runs": len(v)} for k, v in vals.items()}
    return eff


def run_search(configs: list[dict], common: dict | None = None, final_test: bool = True) -> dict:
    """Train every configuration (VALIDATION metrics only), select the best, promote it, then evaluate it ONCE on the test split."""
    from .train import train
    from . import dataset as ds
    common = common or {}; df = ds.load_splits(); results = []
    for i, c in enumerate(configs, 1):
        print(f"\n=== experiment {i}/{len(configs)}: {c.get('name')} ===")
        results.append(train({**common, **c}, df=df))
    best = max(results, key=lambda r: (r["val_f1"], -r["val_loss"]))          # selection rule: validation F1, then validation loss
    info = registry.promote(best)
    report = {"generated": datetime.now().isoformat(timespec="seconds"), "n_experiments": len(results), "selection_metric": "validation F1 (tie: validation loss)",
              "test_set_used_for_selection": False, "best_run_id": best["run_id"], "best_name": best["name"],
              "runs": sorted([{"run_id": r["run_id"], "name": r["name"], "val_f1": r["val_f1"], "val_loss": r["val_loss"], "val": r["val"], "duration_s": r["duration_s"],
                               "best_epoch": r["best_epoch"], "early_stopped": r["early_stopped"],
                               "params": {k: r["cfg"][k] for k in ("arch", "lr", "batch_size", "optimizer", "weight_decay", "dropout", "epochs", "img_size", "subset")}}
                              for r in results], key=lambda x: (-x["val_f1"], x["val_loss"])),
              "hyperparameter_effects": hyperparameter_effects(results) if len(results) > 1 else {}, "search_space": SPACE}
    if final_test:
        report["final_test"] = final_test_evaluation(best["run_id"], best["cfg"])
    config.TUNING_DIR.mkdir(parents=True, exist_ok=True)
    (config.TUNING_DIR / "tuning_report.json").write_text(json.dumps(report, indent=2, default=str))
    (config.TUNING_DIR / "tuning_report.md").write_text(markdown_report(report))
    return report


def final_test_evaluation(run_id: str, cfg: dict | None = None) -> dict:
    """The single, final evaluation of the SELECTED model on the held-out test split. Results are written to the run's
    evaluation.json, logged to that MLflow run and copied into models/best_info.json. Never used to choose anything."""
    import torch, mlflow
    from mlflow.tracking import MlflowClient
    from . import dataset as ds
    from .model import load_checkpoint
    from .train import predict_loader, set_seed
    ck = config.CHECKPOINT_DIR / f"{run_id}.pt"
    model, meta = load_checkpoint(ck, config.DEVICE); df = ds.load_splits(); c = cfg or meta.get("config", {})
    df = ds.subsample(df, c.get("subset"), c.get("seed", config.SEED)); set_seed(c.get("seed", config.SEED))
    loaders = ds.make_loaders(df, c.get("batch_size", 32), meta["img_size"], 0.0, "none", 0)
    y, p = predict_loader(model, loaders["test"], config.DEVICE); tm = ev.compute_metrics(y, p)
    out = config.REPORTS_DIR / run_id; out.mkdir(parents=True, exist_ok=True)
    ev.plot_confusion(y, p, out / "confusion_matrix_test.png", "Confusion matrix (TEST)"); roc = ev.plot_roc(y, p, out / "roc_curve_test.png")
    (out / "classification_report_test.txt").write_text(ev.text_report(y, p))
    f = out / "evaluation.json"; d = json.loads(f.read_text())
    d.update({"test_metrics": tm, "test_y_true": y.tolist(), "test_p_fake": p.tolist(), "test_roc": ({"fpr": roc[0].tolist(), "tpr": roc[1].tolist()} if roc else None),
              "test_evaluated_at": datetime.now().isoformat(timespec="seconds"), "n_test": int(len(y))})
    f.write_text(json.dumps(d))
    try:
        mlflow.set_tracking_uri(config.TRACKING_URI); cl = MlflowClient()
        for k, v in tm.items():
            if not np.isnan(v): cl.log_metric(run_id, f"test_{k}", float(v))
        for a in ("confusion_matrix_test.png", "roc_curve_test.png", "classification_report_test.txt"):
            if (out / a).exists(): cl.log_artifact(run_id, str(out / a), "evaluation")
        cl.set_tag(run_id, "test_evaluated", "true")
    except Exception as e:
        print("MLflow test logging skipped:", e)
    bi = config.MODELS_DIR / "best_info.json"
    if bi.exists():
        info = json.loads(bi.read_text()); info["test"] = tm; info["n_test"] = int(len(y)); bi.write_text(json.dumps(info, indent=2))
    return {"run_id": run_id, "metrics": tm, "n_test": int(len(y)), "note": "evaluated once, after model selection"}


def markdown_report(r: dict) -> str:
    L = [f"# DeepLens hyper-parameter experiment report", f"_Generated {r['generated']}_  ", f"**Experiments executed:** {r['n_experiments']}  ", f"**Selection:** {r['selection_metric']}; test set used for selection: **{r['test_set_used_for_selection']}**  ",
         f"**Best run:** `{r['best_name']}` ({r['best_run_id'][:8]})", "", "| rank | run | arch | lr | batch | optimizer | wd | dropout | best epoch | val F1 | val loss | time (s) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, x in enumerate(r["runs"], 1):
        p = x["params"]; L.append(f"| {i} | {x['name']} | {p['arch']} | {p['lr']} | {p['batch_size']} | {p['optimizer']} | {p['weight_decay']} | {p['dropout']} | {x['best_epoch']} | {x['val_f1']:.4f} | {x['val_loss']:.4f} | {x['duration_s']:.0f} |")
    if r.get("hyperparameter_effects"):
        L += ["", "## Mean validation F1 per hyper-parameter value (executed runs only)"]
        for hp, vals in r["hyperparameter_effects"].items():
            L.append(f"- **{hp}**: " + ", ".join(f"{k} → {v['mean_val_f1']:.4f} (n={v['runs']})" for k, v in vals.items()))
    if r.get("final_test"):
        t = r["final_test"]["metrics"]; L += ["", "## Final test evaluation of the selected model (evaluated once)", "- " + ", ".join(f"{k} {v:.4f}" for k, v in t.items()) + f"  (n_test={r['final_test']['n_test']})"]
    return "\n".join(L)
