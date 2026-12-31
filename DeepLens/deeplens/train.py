"""Training pipeline: PyTorch loop + validation + early stopping + LR scheduling + MLflow tracking.

The TEST split is never touched here. Models are compared and selected on VALIDATION metrics only; the single final
test evaluation happens afterwards in deeplens/tuning.py (final_test_evaluation)."""
from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import config
from . import dataset as ds, evaluate as ev, tracking, preprocessing as pp
from .model import build_model, save_checkpoint
from .gradcam import GradCAM, overlay

DEFAULTS = dict(name="run", arch=config.DEFAULT_ARCH, lr=3e-4, batch_size=32, epochs=8, optimizer="adamw", weight_decay=1e-4,
                dropout=0.3, label_smoothing=0.0, aug_strength=0.4, img_size=config.IMG_SIZE, pretrained=True, scheduler="plateau",
                patience=3, balance="weights", amp="auto", num_workers=0, seed=config.SEED, subset=None, loss="cross_entropy",
                freeze_epochs=0, clip_grad=0.0, resume=False)


def set_seed(s: int = config.SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def make_optimizer(name: str, params, lr: float, wd: float):
    name = name.lower()
    if name == "adam":  return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw": return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "sgd":   return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    raise ValueError(f"Unknown optimizer '{name}' (adam | adamw | sgd)")


@torch.no_grad()
def predict_loader(model, loader, device):
    """Softmax P(FAKE) for every sample, in loader order. Evaluation mode, no gradients, no parameter updates."""
    model.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train_one_epoch(model, loader, crit, opt, device, scaler=None, use_amp=False, clip=0.0, frozen=False):
    """One pass over the training set. The classic PyTorch step: zero_grad -> forward -> loss -> backward -> step."""
    model.train()                                            # enables dropout / batch-norm updates
    if frozen:
        model.features.eval()                                # head-only warm-up: the pretrained backbone (incl. its batch-norm statistics) stays untouched
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()                                      # 1. clear gradients from the previous batch
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)                                   # 2. forward pass: [B,3,S,S] -> logits [B,2]
            loss = crit(out, y)                              # 3. loss between logits and labels
        if scaler is not None:
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()                                  # 4. back-propagation: d(loss)/d(parameters)
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)   # bounds the update size (useful when fine-tuning pretrained weights)
            opt.step()                                       # 5. parameter update
        total += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
    return total / n, correct / n


@torch.no_grad()
def predict_logits(model, loader, device):
    """z = logit(FAKE) - logit(REAL) for every sample (input of temperature scaling) and the labels, in loader order. Evaluation mode, no gradients."""
    model.eval(); zs, ys = [], []
    for x, y in loader:
        o = model(x.to(device)); zs.append((o[:, 1] - o[:, 0]).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(zs)


@torch.no_grad()                                             # validation never builds a graph or updates weights
def validate(model, loader, crit, device):
    model.eval()                                             # dropout off, batch-norm uses running statistics
    total, correct, n, ps, ys = 0.0, 0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device); out = model(x); loss = crit(out, y)
        total += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        ps.append(torch.softmax(out, 1)[:, 1].cpu().numpy()); ys.append(y.cpu().numpy())
    return total / n, correct / n, np.concatenate(ys), np.concatenate(ps)


def _data_kind() -> str:
    return "smoke_test" if config.SMOKE_MARKER.exists() else "real"


def _fingerprint(df) -> str:
    import hashlib
    return hashlib.sha1(("".join(sorted(df["path"].astype(str))) + "".join(df["split"])).encode()).hexdigest()[:12]


def train(cfg: dict, df=None) -> dict:
    import mlflow
    cfg = {**DEFAULTS, **cfg}; set_seed(cfg["seed"]); device = config.DEVICE
    df = ds.load_splits() if df is None else df; ds.assert_no_leakage(df)
    df = ds.subsample(df, cfg["subset"], cfg["seed"])
    loaders = ds.make_loaders(df, cfg["batch_size"], cfg["img_size"], cfg["aug_strength"], cfg["balance"], cfg["num_workers"], cfg["seed"])
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}

    model = build_model(cfg["arch"], cfg["pretrained"], cfg["dropout"]).to(device)
    cw = ds.class_weights(parts["train"].label.values) if cfg["balance"] == "weights" else None
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device) if cw else None, label_smoothing=cfg["label_smoothing"])
    opt = make_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
    sched = {"plateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1),
             "cosine": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"]), "none": lambda: None}[cfg["scheduler"]]()
    use_amp = (cfg["amp"] is True or cfg["amp"] == "auto") and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    tracking.setup()
    rpath = config.CHECKPOINT_DIR / f"{cfg['name']}.resume.pt"; fp = _fingerprint(df) + json.dumps({k: cfg[k] for k in sorted(cfg) if k != "resume"}, default=str)
    resume = torch.load(str(rpath), map_location="cpu", weights_only=False) if cfg["resume"] and rpath.exists() else None
    if resume is not None and resume["fp"] != fp:
        print(f"[{cfg['name']}] resume file belongs to a different configuration/dataset; starting fresh"); resume = None
    with (mlflow.start_run(run_id=resume["run_id"]) if resume else mlflow.start_run(run_name=cfg["name"])) as run:
        rid = run.info.run_id
        if not resume: mlflow.log_params({"arch": cfg["arch"], "model_architecture": cfg["arch"], "lr": cfg["lr"], "batch_size": cfg["batch_size"], "epochs_max": cfg["epochs"],
                           "optimizer": cfg["optimizer"], "loss": f"CrossEntropyLoss(label_smoothing={cfg['label_smoothing']}, class_weights={bool(cw)})",
                           "weight_decay": cfg["weight_decay"], "dropout": cfg["dropout"], "label_smoothing": cfg["label_smoothing"], "aug_strength": cfg["aug_strength"],
                           "img_size": cfg["img_size"], "seed": cfg["seed"], "pretrained_requested": cfg["pretrained"], "pretrained_loaded": model.pretrained_loaded,
                           "scheduler": cfg["scheduler"], "early_stopping_patience": cfg["patience"], "balance": cfg["balance"], "amp": use_amp, "device": str(device),
                           "subset_per_class": cfg["subset"] or "all", "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
                           "train_real": int((parts["train"].label == 0).sum()), "train_fake": int((parts["train"].label == 1).sum()), "dataset_fingerprint": _fingerprint(df),
                           "input_shape": f"[{cfg['batch_size']}, 3, {cfg['img_size']}, {cfg['img_size']}]", "output_shape": f"[{cfg['batch_size']}, 2]",
                           "freeze_epochs": cfg["freeze_epochs"], "clip_grad": cfg["clip_grad"]})
        mlflow.set_tags({"data_kind": _data_kind(), "preprocess": "whole_image", "model_version": config.MODEL_VERSION, "stage": "tuning"})
        hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lr", "epoch_s")}
        best, best_state, bad, t0, stopped, best_ep, ep0 = (-1.0, 9e9), None, 0, time.time(), False, 0, 0
        if resume:                                                      # checkpoint recovery: continue exactly where the interrupted run stopped
            model.load_state_dict(resume["model"]); opt.load_state_dict(resume["opt"])
            if sched is not None and resume["sched"]: sched.load_state_dict(resume["sched"])
            hist, best, best_state, bad, best_ep, ep0 = resume["hist"], resume["best"], resume["best_state"], resume["bad"], resume["best_ep"], resume["epoch"]
            t0 = time.time() - resume["elapsed"]; print(f"[{cfg['name']}] resumed after epoch {ep0}")
        for ep in range(ep0, cfg["epochs"]):
            te = time.time(); lr_now = opt.param_groups[0]["lr"]
            frozen = ep < cfg["freeze_epochs"]
            for prm in model.features.parameters():
                prm.requires_grad = not frozen
            trl, tra = train_one_epoch(model, loaders["train"], crit, opt, device, scaler, use_amp, cfg["clip_grad"], frozen)
            vl, va, yv, pv = validate(model, loaders["val"], crit, device); vm = ev.compute_metrics(yv, pv)
            if sched is not None:
                sched.step(vl) if cfg["scheduler"] == "plateau" else sched.step()
            dt = time.time() - te
            for k, v in zip(hist, (trl, vl, tra, va, vm["f1"], lr_now, dt)): hist[k].append(float(v))
            mlflow.log_metrics({"train_loss": trl, "val_loss": vl, "train_accuracy": tra, "val_accuracy": va, "learning_rate": lr_now, "epoch_time_s": dt,
                                **{f"val_{k}": v for k, v in vm.items() if not np.isnan(v)}}, step=ep)
            print(f"[{cfg['name']}] ep{ep+1}/{cfg['epochs']} loss {trl:.4f}/{vl:.4f} acc {tra:.3f}/{va:.3f} val_f1 {vm['f1']:.4f} lr {lr_now:.2e} {dt:.1f}s")
            score = (vm["f1"], -vl)                          # model selection uses VALIDATION F1 (tie: lower val loss)
            if score > (best[0], -best[1]):
                best = (vm["f1"], vl); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; best_ep = ep; bad = 0
            else:
                bad += 1
            config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"fp": fp, "run_id": rid, "epoch": ep + 1, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict() if sched is not None else None,
                        "hist": hist, "best": best, "best_state": best_state, "bad": bad, "best_ep": best_ep, "elapsed": time.time() - t0}, str(rpath))
            if bad and cfg["patience"] and bad >= cfg["patience"]:
                stopped = True; print(f"[{cfg['name']}] early stopping at epoch {ep+1} (no val-F1 gain for {bad} epochs)"); break
        duration = time.time() - t0
        rpath.unlink(missing_ok=True)                                  # run finished: the recovery file is no longer needed
        model.load_state_dict(best_state)
        yv, pv = predict_loader(model, loaders["val"], device); vmet = ev.compute_metrics(yv, pv)
        mlflow.log_metrics({"training_duration_s": duration, "best_epoch": best_ep + 1, "epochs_run": len(hist["train_loss"]), "best_val_f1": vmet["f1"], "best_val_loss": best[1]})
        mlflow.set_tag("early_stopped", str(stopped))

        out = config.REPORTS_DIR / rid; out.mkdir(parents=True, exist_ok=True); config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        meta = {"arch": cfg["arch"], "dropout": cfg["dropout"], "img_size": cfg["img_size"], "mean": list(config.MEAN), "std": list(config.STD), "classes": config.CLASSES,
                "class_to_index": {c: i for i, c in enumerate(config.CLASSES)}, "preprocess": "whole_image", "run_id": rid, "name": cfg["name"], "data_kind": _data_kind(),
                "model_version": config.MODEL_VERSION, "pretrained_loaded": model.pretrained_loaded, "val_metrics": vmet, "config": {k: cfg[k] for k in cfg}}
        ckpt = config.CHECKPOINT_DIR / f"{rid}.pt"; save_checkpoint(model, ckpt, meta)
        (out / "model_config.json").write_text(json.dumps(meta, indent=2, default=str))
        ev.plot_history(hist, out / "training_curves.png"); ev.plot_confusion(yv, pv, out / "confusion_matrix_validation.png", "Confusion matrix (validation)")
        roc = ev.plot_roc(yv, pv, out / "roc_curve_validation.png")
        (out / "classification_report_validation.txt").write_text(ev.text_report(yv, pv))
        stats = config.DATA_PROCESSED / "dataset_stats.json"
        if stats.exists(): (out / "dataset_metadata.json").write_text(stats.read_text())
        json.dump({"run_id": rid, "name": cfg["name"], "val_metrics": vmet, "history": hist, "y_true": yv.tolist(), "p_fake": pv.tolist(),
                   "roc": ({"fpr": roc[0].tolist(), "tpr": roc[1].tolist()} if roc else None), "duration_s": duration, "params": cfg, "data_kind": _data_kind(),
                   "best_epoch": best_ep + 1, "early_stopped": stopped, "test_metrics": None}, open(out / "evaluation.json", "w"))
        _gradcam_samples(model, parts["val"], out, cfg["img_size"])
        mlflow.log_artifacts(str(out), artifact_path="evaluation")
        _log_mlflow_model(model, cfg["img_size"])
        return {"run_id": rid, "name": cfg["name"], "val": vmet, "val_f1": vmet["f1"], "val_loss": best[1], "ckpt": str(ckpt), "dir": str(out), "cfg": cfg, "duration_s": duration,
                "best_epoch": best_ep + 1, "early_stopped": stopped}


def _log_mlflow_model(model, size: int):
    """Log the PyTorch model with a signature and input example (works on MLflow 2.x and 3.x)."""
    import inspect, mlflow
    from mlflow.models import infer_signature
    model.eval(); x = np.zeros((1, 3, size, size), np.float32)
    with torch.no_grad():
        y = model(torch.from_numpy(x)).numpy()
    params = inspect.signature(mlflow.pytorch.log_model).parameters
    kw = {"serialization_format": "pickle"} if "serialization_format" in params else {}
    name_kw = "name" if "name" in params else "artifact_path"
    mlflow.pytorch.log_model(model, **{name_kw: "model"}, signature=infer_signature(x, y), input_example=x, **kw)


def _gradcam_samples(model, part, out: Path, size: int, n: int = 4):
    import cv2
    cam = GradCAM(model)
    try:
        samp = part.sample(min(n, len(part)), random_state=config.SEED)
        for i, r in enumerate(samp.itertuples()):
            rgb = pp.prepare_whole(cv2.imread(str(ds.resolve(r.path))), size)
            heat = overlay(rgb, cam(pp.to_tensor(rgb)))
            cv2.imwrite(str(out / f"gradcam_{i}_{config.CLASSES[r.label]}.png"), cv2.cvtColor(np.hstack([rgb, heat]), cv2.COLOR_RGB2BGR))
    finally:
        cam.remove()                                         # hooks must be removed before MLflow pickles the model
