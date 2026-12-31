"""Evaluation of DeepLens models.

  python scripts/evaluate.py                                   final evaluation of the deployed model on the held-out TEST split (use once)
  python scripts/evaluate.py --calibrate RUN [--max-side N]    fit temperature + REAL/FAKE/UNCERTAIN thresholds on the VALIDATION split only
  python scripts/evaluate.py --scientific RUN [RUN ...]        side-by-side evaluation (CIFAKE test, unseen holdout, robustness, real-photo resolution
                                                               probe, out-of-distribution inputs, latency/memory) -> reports/evaluation/scientific_evaluation.json
Selection of models and thresholds never uses test data; --scientific only reads it."""
import argparse, json, sys, time, zipfile
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

IMG = (".jpg", ".jpeg", ".png")


def final_default():
    from deeplens import tuning
    from deeplens.info import best_info
    info = best_info()
    if not info: sys.exit("No trained model (models/best_info.json). Run: python scripts/tune.py")
    res = tuning.final_test_evaluation(info["run_id"])
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "split": "held-out TEST", "model": info["name"], **res}
    (config.EVALUATION_DIR / "final_evaluation.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))


# ----------------------------------------------------------------------------- data
def official_test(zip_path: Path):
    """The 20,000 official CIFAKE test images read straight from the archive (no extracted copy). Returns BGR arrays, labels, and a mask of the images that
    were already in the project's TEST split. Images whose bytes also occur in train/validation are dropped (leakage guard)."""
    import cv2, hashlib, numpy as np, pandas as pd
    used = {(c, f.name) for c in config.CLASSES for f in (config.EXTRACTED_DIR / "test" / c).glob("*") if f.suffix.lower() in IMG}
    sp = pd.read_csv(config.SPLIT_CSV); seen = set(sp[sp.split.isin(["train", "val"])].sha1)
    X, y, orig, dropped = [], [], [], 0
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            if not n.startswith("test/") or not n.lower().endswith(IMG): continue
            cls = n.split("/")[1]; data = z.read(n)
            if hashlib.sha1(data).hexdigest() in seen: dropped += 1; continue
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            X.append(im); y.append(config.CLASSES.index(cls)); orig.append((cls, n.split("/")[-1]) in used)
    return X, np.array(y), np.array(orig), dropped


class Scorer:
    """Batched version of the deployed pipeline (same preprocessing function, calibration and thresholds as deeplens.inference.Detector)."""
    def __init__(self, run_id):
        import torch
        from deeplens import registry
        torch.set_num_threads(1)
        self.model, self.meta = registry.load_logged_model(run_id, torch.device("cpu")); self.model.eval()
        self.size, self.mean, self.std = int(self.meta["img_size"]), self.meta["mean"], self.meta["std"]
        self.mode = self.meta.get("resize_mode", "center_crop"); self.tta = bool(self.meta.get("tta"))
        self.T = float((self.meta.get("calibration") or {}).get("temperature", 1.0)); d = self.meta.get("decision") or {}
        self.t_real, self.t_fake = float(d.get("t_real", .5)), float(d.get("t_fake", .5)); self.run_id = run_id

    def tensors(self, imgs):
        import numpy as np, torch
        from deeplens import preprocessing as pp
        a = np.stack([pp.prepare_whole(b, self.size, self.mode) for b in imgs]).astype(np.float32) / 255.0
        a = (a - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
        return torch.from_numpy(a.transpose(0, 3, 1, 2).copy())

    def z(self, imgs, bs=256):
        import numpy as np, torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(imgs), bs):
                x = self.tensors(imgs[i:i + bs]); o = self.model(x)
                if self.tta: o = (o + self.model(torch.flip(x, dims=[3]))) / 2
                out.append((o[:, 1] - o[:, 0]).numpy())
        return np.concatenate(out)

    def p(self, imgs):
        from deeplens.evaluate import apply_temperature
        z = self.z(imgs); return apply_temperature(z, self.T), apply_temperature(z, 1.0)


def rates(pc, y, tr, tf):
    """Outcome rates of the three-outcome policy for a set of images."""
    import numpy as np
    from deeplens.evaluate import decide, wilson_ci
    lab = np.array([decide(float(v), tr, tf) for v in pc]); out = {"n": int(len(y))}
    for cls, nm in ((0, "genuine"), (1, "fake")):
        m = y == cls; n = int(m.sum())
        if n:
            for l in ("REAL", "FAKE", "UNCERTAIN"):
                k = int((lab[m] == l).sum()); out[f"{nm}_{l}"] = k / n; out[f"{nm}_{l}_ci"] = wilson_ci(k, n)
    return out


# ----------------------------------------------------------------------------- perturbations (applied to BGR uint8 test images)
def perturbations():
    import cv2, numpy as np
    rng = np.random.default_rng(0)
    def jpeg(q): return lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    def resize(f): return lambda im: cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
    def blur(s): return lambda im: cv2.GaussianBlur(im, (0, 0), s)
    def noise(s): return lambda im: np.clip(im.astype(np.float32) + rng.normal(0, s, im.shape), 0, 255).astype(np.uint8)
    def bright(f): return lambda im: np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8)
    def contrast(f): return lambda im: np.clip((im.astype(np.float32) - 128) * f + 128, 0, 255).astype(np.uint8)
    def crop(f): return lambda im: cv2.resize(im[int(im.shape[0] * (1 - f) / 2):int(im.shape[0] * (1 + f) / 2), int(im.shape[1] * (1 - f) / 2):int(im.shape[1] * (1 + f) / 2)], (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
    return {"clean": lambda im: im, "JPEG q90": jpeg(90), "JPEG q70": jpeg(70), "JPEG q50": jpeg(50), "JPEG q30": jpeg(30), "resize x0.75": resize(.75), "resize x0.5": resize(.5),
            "blur s=0.6": blur(.6), "blur s=1.0": blur(1.0), "noise s=5": noise(5), "noise s=10": noise(10), "brightness x0.7": bright(.7), "brightness x1.3": bright(1.3),
            "contrast x0.7": contrast(.7), "crop 80%": crop(.8)}


def photo_crops(rng, n_crops=40, sizes=(32, 64, 128, 256, 512)):
    """Real photographs bundled with scikit-image (astronaut, cat, coffee, rocket; grayscale: camera, coins) cut into random crops at several resolutions.
    Only 6 source photographs exist offline, so this is a *probe* of behaviour on real, large photographs, not a representative test set."""
    import cv2, skimage.data as d
    src = {"astronaut": d.astronaut(), "cat": d.chelsea(), "coffee": d.coffee(), "rocket": d.rocket(), "camera (gray)": d.camera(), "coins (gray)": d.coins()}
    out = {s: [] for s in sizes}
    for name, im in src.items():
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR) if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR); h, w = im.shape[:2]
        for _ in range(n_crops):
            c = int(min(h, w) * rng.uniform(.5, 1.0)); y0, x0 = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1)); crop = im[y0:y0 + c, x0:x0 + c]
            for s in sizes:
                out[s].append(cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA if c > s else cv2.INTER_CUBIC))
    return out, len(src)


def ood_inputs(rng):
    import cv2, numpy as np, skimage.data as d
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return {"Gaussian noise 64px": [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(60)], "uniform grey 64px": [np.full((64, 64, 3), v, np.uint8) for v in range(40, 220, 3)],
            "text page (document)": [g(d.page()), g(d.text())], "microscopy / medical": [cv2.cvtColor(d.immunohistochemistry(), cv2.COLOR_RGB2BGR), cv2.cvtColor(d.retina(), cv2.COLOR_RGB2BGR), g(d.cell())],
            "astronomy": [cv2.cvtColor(d.hubble_deep_field(), cv2.COLOR_RGB2BGR), g(d.moon())], "texture (grass/brick/gravel)": [g(d.grass()), g(d.brick()), g(d.gravel())]}


def efficiency(run_id, imgs):
    """Latency / throughput / size / memory of one model. Run in a FRESH process (see efficiency_table) so peak memory is attributable to this model."""
    import numpy as np
    import resource
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    sc = Scorer(run_id); tta_used = sc.tta; sc.tta = False            # architecture cost only; flip-averaging (TTA) doubles the forward passes
    sc.z(imgs[:8]); lat = []
    for i in range(60):
        t = time.perf_counter(); sc.z(imgs[i:i + 1]); lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter(); sc.z(imgs[:512]); thr = 512 / (time.perf_counter() - t); peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    n = sum(p.numel() for p in sc.model.parameters())
    return {"parameters": int(n), "size_mb_fp32": round(n * 4 / 1e6, 1), "latency_ms_batch1_median": round(float(np.median(lat)), 1), "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
            "throughput_img_s_batch256": round(thr, 1), "peak_rss_mb": round(peak), "rss_before_model_mb": round(base), "tta_enabled_in_deployment": tta_used, "device": "cpu (1 thread)"}


def efficiency_table(run_ids):
    import subprocess
    f = config.EVALUATION_DIR / "efficiency.json"; out = json.loads(f.read_text()) if f.exists() else {}          # merge: one file for all models
    for rid in run_ids:
        r = subprocess.run([sys.executable, __file__, "--efficiency-one", rid], capture_output=True, text=True, timeout=900)
        out[rid] = json.loads(r.stdout.strip().splitlines()[-1])
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True); (config.EVALUATION_DIR / "efficiency.json").write_text(json.dumps(out, indent=2)); return out


def promote_run(run_id):
    """Make a trained, calibrated run the deployed champion (checkpoint + MLflow registry alias + metadata), then run the single final test evaluation."""
    from deeplens import registry, tuning
    from mlflow.tracking import MlflowClient
    r = MlflowClient().get_run(run_id); ev_ = json.loads((config.REPORTS_DIR / run_id / "evaluation.json").read_text())
    res = {"ckpt": str(config.CHECKPOINT_DIR / f"{run_id}.pt"), "run_id": run_id, "name": r.info.run_name, "val_f1": r.data.metrics["best_val_f1"], "val_loss": float(ev_["history"]["val_loss"][int(ev_["best_epoch"]) - 1])}
    info = registry.promote(res); tuning.final_test_evaluation(run_id, ev_.get("config")); return info


def scientific(run_ids):
    import numpy as np
    from deeplens import evaluate as ev, tracking
    from mlflow.tracking import MlflowClient
    tracking.setup(); cl = MlflowClient(); rng = np.random.default_rng(0)
    X, y, orig, dropped = official_test(config.DATASET_ZIP); print(f"official test: {len(X)} images ({int(orig.sum())} in the original test split, {dropped} dropped as duplicates of train/val)")
    sub = rng.choice(np.where(~orig)[0], 1500, replace=False); P = perturbations(); crops, n_src = photo_crops(rng); ood = ood_inputs(rng)
    res = {"generated": datetime.now().isoformat(timespec="seconds"), "n_total": len(X), "n_original_test": int(orig.sum()), "n_unseen": int((~orig).sum()), "dropped_duplicates": dropped, "models": {}}
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    for rid in run_ids:
        cache = config.EVALUATION_DIR / f"_scientific_{rid}.json"                      # per-model cache: an interrupted evaluation resumes with the next model
        if cache.exists():
            M = json.loads(cache.read_text()); res["models"][M["name"]] = M; print("cached", M["name"]); continue
        run = cl.get_run(rid); sc = Scorer(rid); t0 = time.time(); print("scoring", run.info.run_name, flush=True)
        pc, pr = sc.p(X)
        M = {"run_id": rid, "name": run.info.run_name, "arch": run.data.params.get("arch"), "img_size": sc.size, "params": dict(run.data.params), "train_seconds": run.data.metrics.get("duration_s"),
             "calibration": sc.meta.get("calibration"), "decision": sc.meta.get("decision"), "tta": sc.tta, "domain": sc.meta.get("domain")}
        for nm, m in (("original_test", orig), ("unseen_holdout", ~orig), ("full_official_test", np.ones(len(y), bool))):
            f = ev.full_metrics(y[m], pc[m]); f["raw_ece"] = ev.ece_score(y[m], pr[m]); f["raw_brier"] = float(np.mean((pr[m] - y[m]) ** 2))
            f["auc_ci"] = ev.bootstrap_ci(y[m], pc[m], lambda a, b: ev.roc_auc_score(a, b), 200); f["acc_ci"] = ev.wilson_ci(f["tp"] + f["tn"], f["n"])
            f["fpr_ci"] = ev.wilson_ci(f["fp"], f["fp"] + f["tn"]); f["fnr_ci"] = ev.wilson_ci(f["fn"], f["fn"] + f["tp"])
            f["at_0.5_uncalibrated"] = ev.full_metrics(y[m], pr[m]); f["policy"] = ev.policy_report(y[m], pc[m], sc.t_real, sc.t_fake); M[nm] = f
        M["robustness"] = {}
        for k, fn in P.items():
            pcr, _ = sc.p([fn(X[i]) for i in sub]); f = ev.full_metrics(y[sub], pcr)
            M["robustness"][k] = {"accuracy": f["accuracy"], "fpr": f["false_positive_rate"], "fnr": f["false_negative_rate"], "roc_auc": f["roc_auc"], "policy": rates(pcr, y[sub], sc.t_real, sc.t_fake)}
        M["real_photo_probe"] = {"n_source_photos": n_src, "by_resolution": {}}
        for s, imgs in crops.items():
            pcp, _ = sc.p(imgs); r = rates(pcp, np.zeros(len(imgs), int), sc.t_real, sc.t_fake); r["mean_p_fake"] = float(pcp.mean()); r["called_FAKE_at_0.5"] = float((pcp >= .5).mean()); M["real_photo_probe"]["by_resolution"][str(s)] = r
        M["ood"] = {}
        for k, imgs in ood.items():
            pco, _ = sc.p(imgs); r = rates(pco, np.zeros(len(imgs), int), sc.t_real, sc.t_fake); r["mean_p_fake"] = float(pco.mean()); M["ood"][k] = r
        M["efficiency"] = efficiency_table([rid])[rid]; M["eval_seconds"] = round(time.time() - t0); res["models"][run.info.run_name] = M
        cache.write_text(json.dumps(M, indent=2, default=float))
    (config.EVALUATION_DIR / "scientific_evaluation.json").write_text(json.dumps(res, indent=2, default=float)); print("written", config.EVALUATION_DIR / "scientific_evaluation.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", metavar="RUN_ID"); ap.add_argument("--max-side", type=int, default=None); ap.add_argument("--scientific", nargs="+", metavar="RUN_ID")
    ap.add_argument("--efficiency", nargs="+", metavar="RUN_ID"); ap.add_argument("--efficiency-one"); ap.add_argument("--promote", metavar="RUN_ID"); ap.add_argument("--max-fpr", type=float, default=0.05); ap.add_argument("--max-fnr", type=float, default=0.05)
    a = ap.parse_args()
    if a.calibrate:
        from deeplens import registry
        dom = {"min_side": 16, "max_side": a.max_side, "validated_resolution": "32 x 32 px CIFAKE"} if a.max_side else None
        m = registry.calibrate(a.calibrate, a.max_fpr, a.max_fnr, dom); print(json.dumps({k: m[k] for k in ("calibration", "decision", "tta", "domain")}, indent=2))
    elif a.efficiency_one:
        print(json.dumps(efficiency(a.efficiency_one, official_test(config.DATASET_ZIP)[0][:600])))
    elif a.efficiency:
        print(json.dumps(efficiency_table(a.efficiency), indent=2))
    elif a.promote:
        print(json.dumps(promote_run(a.promote), indent=2, default=str))
    elif a.scientific:
        scientific(a.scientific)
    else:
        final_default()
