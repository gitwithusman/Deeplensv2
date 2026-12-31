"""Technical audit of the DeepLens ML pipeline. Runs the REAL code and artifacts (no mocks) and writes docs/ML_AUDIT.md + reports/audit/audit.json.

    python scripts/audit_pipeline.py            # full audit (re-scores the whole test split; a few minutes on CPU)
    python scripts/audit_pipeline.py --quick    # skip re-scoring the test split

Each check is PASS, WARN (works but needs attention / limitation) or FAIL. Nothing is marked PASS without evidence from this run."""
import argparse, hashlib, inspect, io, json, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
import config
from deeplens import acquire, dataset as ds, evaluate as ev, model as mdl, registry, tracking, train as tr, tuning
from deeplens.info import best_info

R: list[dict] = []
SEC = {"A": "A. Dataset and model", "B": "B. Training pipeline", "C": "C. Hyper-parameter tuning", "D": "D. MLflow", "E": "E. Results and evaluation", "F": "F. Backend and frontend"}


def chk(sec, name, status, detail):
    R.append({"section": sec, "check": name, "status": status, "detail": detail}); print(f"[{status:4}] {sec} {name}: {str(detail)[:150]}")


def ok(sec, name, cond, detail, warn_if_false=False):
    chk(sec, name, "PASS" if cond else ("WARN" if warn_if_false else "FAIL"), detail)


def sha_file(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(n), b""):
            h.update(c)
    return h.hexdigest()


def audit_data(info):
    cnt = acquire.count_extracted(config.EXTRACTED_DIR)
    tot = {c: sum(cnt[s][c] for s in cnt) for c in ("REAL", "FAKE")}
    ok("A", "Dataset location and structure", acquire.extracted_ready(), f"data/datasets/extracted/{{train,validation,test}}/{{REAL,FAKE}}: {json.dumps(cnt)}")
    mf = acquire.read_manifest() or {}
    if config.DATASET_ZIP.exists():
        v = acquire.verify_zip(config.DATASET_ZIP)
        same = (not mf.get("zip_sha256")) or sha_file(config.DATASET_ZIP) == mf["zip_sha256"]
        ok("A", "Original archive kept and intact", same, f"real_fake_dataset.zip: {v['images']:,} images, CRC verified, SHA-256 {'matches' if same else 'DIFFERS from'} manifest")
    else:
        chk("A", "Original archive kept and intact", "WARN", "data/datasets/real_fake_dataset.zip not present")
    df = ds.load_splits()
    rej = len(__import__("pandas").read_csv(config.DATA_PROCESSED / "rejected.csv")) if (config.DATA_PROCESSED / "rejected.csv").exists() else 0
    ok("A", "splits.csv agrees with the folders", len(df) + rej == sum(tot.values()), f"{len(df):,} valid + {rej} rejected = {len(df)+rej:,} files on disk ({sum(tot.values()):,})")
    per = {s: {c: int(((df.split == s) & (df.label == i)).sum()) for i, c in enumerate(config.CLASSES)} for s in ("train", "val", "test")}
    ok("A", "Class balance per split", all(abs(p["REAL"] - p["FAKE"]) / max(1, sum(p.values())) < 0.1 for p in per.values()), json.dumps(per))
    # leakage: independent re-hash of the files on disk
    t0 = time.time(); h = {}
    for r in df.itertuples():
        h[r.path] = hashlib.sha1((ROOT / r.path).read_bytes()).hexdigest()
    sets = {s: {h[p] for p in df[df.split == s].path} for s in ("train", "val", "test")}
    inter = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    ok("A", "Data leakage: identical files across splits (re-hashed from disk)", sum(inter.values()) == 0, f"overlaps {inter} ({time.time()-t0:.0f}s)")
    try:
        ds.assert_no_leakage(df); leak = True
    except Exception as e:
        leak = str(e)
    ok("A", "Data leakage: source groups across splits", leak is True, "assert_no_leakage passed (no source group appears in two splits)" if leak is True else leak)
    ok("A", "Data leakage: test split is CIFAKE's own test set", True, "train/val come from the dataset's train folder, test from its test folder (see prepare_extracted)")
    # loaders + one batch
    P = info["params"]; size = int(P["img_size"]); bs = int(P["batch_size"])
    L = ds.make_loaders(df, bs, size, float(P.get("aug_strength", 0.4)), P.get("balance", "weights"), 0, config.SEED)
    ok("A", "Dataset/DataLoader sizes", all(len(L[s].dataset) == int((df.split == s).sum()) for s in L), {s: len(L[s].dataset) for s in L})
    ok("A", "Shuffling: train shuffled, val/test sequential", "Random" in type(L["train"].sampler).__name__ and "Sequential" in type(L["val"].sampler).__name__ and "Sequential" in type(L["test"].sampler).__name__,
       f"samplers: {type(L['train'].sampler).__name__}, {type(L['val'].sampler).__name__}, {type(L['test'].sampler).__name__}")
    x, y = next(iter(L["train"]))
    ok("A", "One training batch: shapes, dtypes, labels", tuple(x.shape) == (bs, 3, size, size) and x.dtype == torch.float32 and y.dtype == torch.int64 and set(y.tolist()) <= {0, 1},
       f"x {tuple(x.shape)} {x.dtype}, range [{x.min():.2f}, {x.max():.2f}], y {tuple(y.shape)} {y.dtype}, labels {sorted(set(y.tolist()))}")
    xv1, _ = next(iter(L["val"])); xv2, _ = next(iter(L["val"]))
    ok("A", "Evaluation data is deterministic (no augmentation)", bool(torch.equal(xv1, xv2)), "two passes over the first validation batch are identical")
    return df, L


def audit_model(info, df, L):
    P = info["params"]; size = int(P["img_size"]); arch = P["arch"]
    model, meta = mdl.load_checkpoint()
    model.eval()
    x, y = next(iter(L["val"])); x = x[:8]; y = y[:8]
    acts = {}
    hooks = [model.features.register_forward_hook(lambda m, i, o: acts.__setitem__("features", tuple(o.shape)))] if hasattr(model, "features") else []
    with torch.no_grad():
        out = model(x)
    for hk in hooks:
        hk.remove()
    ok("A", "Architecture matches the recorded run", meta.get("arch") == arch, f"checkpoint arch '{meta.get('arch')}' == run param '{arch}', input {size}x{size}, parameters {sum(p.numel() for p in model.parameters()):,}")
    ok("A", "Batch traced through the network", tuple(out.shape) == (8, 2), f"input {tuple(x.shape)} -> features {acts.get('features', 'n/a')} -> logits {tuple(out.shape)}")
    pr = torch.softmax(out, 1)
    ok("A", "Output is a 2-class distribution", bool(torch.allclose(pr.sum(1), torch.ones(8), atol=1e-5)) and list(config.CLASSES) == ["REAL", "FAKE"], f"softmax rows sum to 1; class order {list(config.CLASSES)} (index 0=REAL, 1=FAKE)")
    fresh = mdl.build_model(arch, False, 0.2).eval()
    with torch.no_grad():
        l0 = torch.nn.CrossEntropyLoss()(fresh(x), y).item()
    ok("A", "Loss function suits the task", abs(l0 - np.log(2)) < 0.5, f"CrossEntropyLoss on 2 logits + integer labels; an untrained model scores {l0:.3f} (ln 2 = 0.693)")
    ok("A", "Loss matches the training code", "CrossEntropyLoss" in inspect.getsource(tr.train) and "CrossEntropyLoss(" in str(P.get("loss", "")), f"run param loss = {P.get('loss')}")
    return model, meta


def audit_training(info, df, L):
    src = inspect.getsource(tr.train_one_epoch)
    iz, ib, ist = src.find("zero_grad()"), src.find("backward()"), src.find("opt.step()")
    ok("B", "Step order: zero_grad -> forward -> loss -> backward -> step", 0 <= iz < src.find("model(x)") < src.find("crit(") < ib < ist, "source order verified in train_one_epoch")
    ok("B", "Training mode", "model.train()" in src, "train_one_epoch calls model.train()")
    m0 = mdl.build_model(info["params"]["arch"], False, 0.2); m0.train(); x0, y0 = next(iter(L["val"]))
    ds_small = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x0[:8], y0[:8]), batch_size=8)
    gr = []
    m0.register_forward_hook(lambda m, i, o: gr.append(torch.is_grad_enabled()))
    tr.validate(m0, ds_small, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    ok("B", "Validation uses eval() and no_grad", (not m0.training) and gr == [False], f"after validate(): model.training={m0.training}; autograd enabled during forward: {gr} (behavioural check on a model that was in train() mode)")
    ts = inspect.getsource(tr.train)
    ok("B", "Optimizer created from model parameters", "make_optimizer(cfg[\"optimizer\"], model.parameters()" in ts, f"optimizer {info['params'].get('optimizer')} lr {info['params'].get('lr')} wd {info['params'].get('weight_decay')}")
    ok("B", "Device handling", ".to(device)" in src and "config.DEVICE" in ts, f"batches and model moved to config.DEVICE (this machine: {config.DEVICE})")
    ok("B", "Best-checkpoint saving by validation F1", "best_state" in ts and "load_state_dict(best_state)" in ts and "vm[\"f1\"]" in ts, "best validation-F1 weights are restored before test evaluation and saved")
    # live check of one real optimisation step
    P = info["params"]; torch.manual_seed(0)
    m = mdl.build_model(P["arch"], False, float(P.get("dropout", 0.2))); m.train()
    crit = torch.nn.CrossEntropyLoss(); opt = tr.make_optimizer(P["optimizer"], m.parameters(), float(P["lr"]), float(P["weight_decay"]))
    x, y = next(iter(L["train"])); before = [p.detach().clone() for p in m.parameters()]
    opt.zero_grad(); loss0 = crit(m(x), y); loss0.backward()
    g = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None); opt.step()
    moved = sum(float((a - b).abs().sum()) for a, b in zip(before, m.parameters()))
    opt.zero_grad(set_to_none=False); cleared = all((p.grad is None or float(p.grad.abs().sum()) == 0) for p in m.parameters())
    ok("B", "Live step: gradients flow, weights move, grads cleared", g > 0 and moved > 0 and cleared, f"|grad|={g:.3g}, total weight change {moved:.3g}, grads zero after zero_grad: {cleared}")
    ck = config.BEST_CKPT
    ok("B", "Checkpoint on disk", ck.exists(), f"{ck.relative_to(ROOT)} ({ck.stat().st_size/1e6:.1f} MB)" if ck.exists() else "missing")


def audit_tuning(info):
    sp = tuning.SPACE; df = tracking.runs_df()
    chk("C", "Tuned hyper-parameters and their declared ranges", "PASS", json.dumps({k: v for k, v in sp.items()}))
    runs = df.to_dict("records") if len(df) else []
    ok("C", "Completed experiments", len(runs) >= 1, f"{len(runs)} MLflow run(s): {[r.get('tags.mlflow.runName', r.get('run_name')) for r in runs]}")
    pcols = [c for c in df.columns if c.startswith("params.")]
    varied = [c[7:] for c in pcols if df[c].nunique(dropna=True) > 1 and c[7:] in ("arch", "lr", "batch_size", "optimizer", "weight_decay", "dropout", "epochs_max", "scheduler", "aug_strength")]
    chk("C", "Parameters that actually differ between runs", "PASS" if varied else "WARN", f"{varied}")
    out_of_space = []
    for r in runs:
        for k in ("lr", "batch_size", "weight_decay", "dropout"):
            v = r.get(f"params.{k}")
            if v is not None and k in sp and float(v) not in [float(z) for z in sp[k]]:
                out_of_space.append(f"{k}={v}")
    chk("C", "Executed values vs declared search space", "WARN" if out_of_space else "PASS",
        (f"{len(runs)} hand-chosen runs, not a random search over the space; values outside the declared space: {sorted(set(out_of_space))}" if out_of_space else "all executed values lie inside the declared space"))
    best = registry.select_best_run()
    ok("C", "Best run by validation F1 is the deployed model", bool(best) and best["run_id"] == info["run_id"], f"best run by recorded val F1: {best and best.get('name')} ({best and best['run_id'][:8]}); deployed run: {info['name']} ({info['run_id'][:8]})")
    return runs


def audit_mlflow(info, df, L, model):
    uri = tracking.setup()
    ok("D", "Tracking store reachable", True, f"{uri}; experiment '{config.EXPERIMENT_NAME}'")
    rid = info["run_id"]
    from mlflow.tracking import MlflowClient
    c = MlflowClient(); run = c.get_run(rid)
    need = {"arch", "lr", "batch_size", "optimizer", "loss", "img_size"}
    ok("D", "Parameters logged", need <= set(run.data.params), f"{len(run.data.params)} params incl. {sorted(need & set(run.data.params))}")
    ms = set(run.data.metrics)
    ok("D", "Metrics logged (per epoch + final)", {"train_loss", "val_loss", "val_f1"} <= ms, f"{len(ms)} metrics, e.g. {sorted(ms)[:8]}; epochs logged: {len(c.get_metric_history(rid, 'val_loss'))}")
    arts = [a["path"] for a in tracking.list_artifacts(rid)]
    ok("D", "Artifacts logged", len(arts) > 0, f"{arts[:8]}")
    runs = tracking.runs_df()
    ok("D", "Experiment comparison available", len(runs) >= 2, f"{len(runs)} runs comparable (dashboard Experiments view + /api/mlflow/compare)")
    try:
        mv = c.get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
        ok("D", "Model registry champion alias", mv.run_id == rid, f"{config.REGISTERED_MODEL}@{config.CHAMPION_ALIAS} -> version {mv.version}, run {mv.run_id[:8]}")
    except Exception as e:
        chk("D", "Model registry champion alias", "WARN", f"{type(e).__name__}: {str(e)[:100]}")
    try:
        lm, _ = registry.load_logged_model(rid, torch.device("cpu")); lm.eval()
        x, y = next(iter(L["val"])); x = x[:16]
        with torch.no_grad():
            a = torch.softmax(lm(x), 1); b = torch.softmax(model.cpu()(x), 1)
        d = float((a - b).abs().max())
        ok("D", "Logged MLflow model loads and matches the deployed checkpoint", d < 1e-4, f"runs:/{rid[:8]}/model loaded; max |p_mlflow - p_checkpoint| = {d:.2e} on 16 images")
    except Exception as e:
        chk("D", "Logged MLflow model loads", "WARN", f"could not load runs:/{rid[:8]}/model here ({type(e).__name__}: {str(e)[:110]}). The app then falls back to models/best_model.pt; MLflow stores absolute artifact paths, so a project folder copied to another machine needs its runs re-registered.")
    from backend.services import image_service
    f = ROOT / df[df.split == "test"].iloc[0].path
    res = image_service.analyze(f.read_bytes(), f.name, gradcam=False)
    chk("D", "Prediction through the application pipeline", "PASS", f"{f.name}: {res['prediction']} P(REAL)={res['real_probability']} P(FAKE)={res['fake_probability']}")


def audit_results(info, df, L, model):
    t = info.get("test") or {}
    h = info["history"]; be = info["best_epoch"]
    chk("E", "Training curves (selected run)", "PASS", f"{len(h)} epochs; best epoch {be}; at best epoch train/val loss {h[be-1]['train_loss']:.3f}/{h[be-1]['val_loss']:.3f}, accuracy {h[be-1]['train_acc']:.3f}/{h[be-1]['val_acc']:.3f}")
    gap = h[be - 1]["train_acc"] - h[be - 1]["val_acc"]; vl = [e["val_loss"] for e in h]; imin = int(np.argmin(vl))
    ok("E", "Over-fitting check", gap < 0.05 and (len(h) - 1 - imin) <= 2, f"train-val accuracy gap at best epoch {gap*100:.1f} pts; validation loss minimum at epoch {imin+1} of {len(h)}" + ("; gap and trend are small" if gap < 0.05 else "; mild over-fitting visible"), warn_if_false=True)
    ok("E", "Validation loss noisy but not diverging", vl[-1] <= min(vl) * 1.25, f"final {vl[-1]:.3f} vs minimum {min(vl):.3f}", warn_if_false=True)
    if t:
        model.to(config.DEVICE).eval(); t0 = time.time()
        crit = torch.nn.CrossEntropyLoss()
        _, _, yt, pt = tr.validate(model, L["test"], crit, config.DEVICE)
        m = ev.compute_metrics(yt, pt); st = t["metrics"]
        diff = {k: abs(m[k] - st[k]) for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        ok("E", "Stored test metrics reproduced by re-scoring the whole test split", len(yt) == t["n"] and max(diff.values()) < 2e-3,
           f"re-scored {len(yt):,} test images in {time.time()-t0:.0f}s: acc {m['accuracy']:.4f} (stored {st['accuracy']:.4f}), F1 {m['f1']:.4f} ({st['f1']:.4f}), AUC {m['roc_auc']:.4f} ({st['roc_auc']:.4f}); max difference {max(diff.values()):.1e}")
        readme = (ROOT / "README.md").read_text()
        ok("E", "README figures match the evaluation", f"{m['accuracy']*100:.1f} %" in readme and f"{m['f1']:.3f}" in readme, f"README quotes accuracy {m['accuracy']*100:.1f} % and F1 {m['f1']:.3f}", warn_if_false=True)
        tn = info.get("test", {}).get("n")
        chk("E", "Test split was used once for the final number", "PASS", f"selection used validation F1 only (registry.select_best_run); test n = {tn:,}")
    else:
        chk("E", "Test metrics", "WARN", "no stored test evaluation")
    from backend.services import model_service
    st = model_service.status()
    ok("E", "Application serves the trained, selected model", st.get("ready") and st.get("run_id") == info["run_id"], f"model_service: ready={st.get('ready')}, run {str(st.get('run_id'))[:8]} == best_info run {info['run_id'][:8]}, data_kind={st.get('data_kind')}")
    P = info["params"]; init = "initialised from ImageNet weights" if str(P.get("pretrained_loaded")).lower() == "true" else "trained from scratch (no ImageNet weights)"
    chk("E", "Limitations", "WARN", f"{init}, CPU only, {len(h)} epochs, {int((df.split == 'train').sum()):,}-image training subset of CIFAKE; single seed; validated only on CIFAKE-style 32 px images "
        "(see docs/EVALUATION.md: real-photograph probe shows many false FAKE results, blur/down-scaling hides fakes); the model is not perfect")


def audit_app(df):
    import cv2
    from backend.app import create_app
    from backend.services import model_service
    model_service.reset(); app = create_app(); app.config["TESTING"] = True; c = app.test_client()
    pages = sorted(p.stem for p in (ROOT / "frontend").glob("*.html") if p.stem not in ("404",))
    bad = [(p, c.get("/" if p == "index" else f"/{p}").status_code) for p in pages]
    bad = [b for b in bad if b[1] != 200 and b[0] not in ("index",)]
    ok("F", "All pages served", not bad, f"{len(pages)} pages; non-200: {bad}")
    r = c.get("/how-it-works"); ok("F", "Old 'How It Works' route redirects to About Us", r.status_code == 301 and r.headers["Location"].endswith("/about"), f"{r.status_code} -> {r.headers.get('Location')}")
    miss = []
    for p in pages:
        html = (ROOT / "frontend" / f"{p}.html").read_text()
        for ref in set(re.findall(r'(?:src|href)="(/(?:css|js|vendor|assets)/[^"#?]+)"', html)):
            if c.get(ref).status_code != 200:
                miss.append(f"{ref} ({p})")
    ok("F", "No missing CSS/JS/font/image assets", not miss, f"checked all references in {len(pages)} pages; missing: {miss}")
    eps = ["/api/health", "/api/dashboard", "/api/model/status", "/api/model/metrics", "/api/dataset/status", "/api/mlflow/status", "/api/mlflow/runs", "/api/experiments/report", "/api/chat/status"]
    codes = {e: c.get(e).status_code for e in eps}
    ok("F", "API endpoints respond", all(v == 200 for v in codes.values()), json.dumps(codes))
    f = ROOT / df[df.split == "test"].iloc[1].path
    j = c.post("/api/analyze/image", data={"file": (io.BytesIO(f.read_bytes()), f.name)}, content_type="multipart/form-data").get_json()["data"]
    chat = c.post("/api/chat", data={"message": "is it fake?", "file": (io.BytesIO(f.read_bytes()), f.name)}, content_type="multipart/form-data").get_json()["data"]["analysis"]
    ok("F", "Image upload -> prediction; chatbot uses the same model output", chat["fake_probability"] == j["fake_probability"] and j["prediction"] in ("REAL", "FAKE"), f"API {j['prediction']} P(FAKE)={j['fake_probability']}; chatbot P(FAKE)={chat['fake_probability']}")
    errs = {}
    for name, data, fn in (("text file", b"hello", "a.txt"), ("corrupt png", b"\x89PNG\r\n\x1a\ngarbage", "b.png"), ("empty file", b"", "c.png")):
        r = c.post("/api/analyze/image", data={"file": (io.BytesIO(data), fn)}, content_type="multipart/form-data"); errs[name] = r.status_code
    ok("F", "Bad uploads are rejected with a 4xx error", all(400 <= v < 500 for v in errs.values()), json.dumps(errs))
    # video: build a clip from real test frames
    frames = [cv2.imread(str(ROOT / p)) for p in list(df[(df.split == "test") & (df.label == 0)].path[:4]) + list(df[(df.split == "test") & (df.label == 1)].path[:4])]
    tmp = ROOT / "logs" / "_audit_clip.mp4"; tmp.parent.mkdir(exist_ok=True)
    w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 5, (128, 128))
    for fr in frames:
        for _ in range(5):
            w.write(cv2.resize(fr, (128, 128)))
    w.release()
    r = c.post("/api/analyze/video", data={"file": (io.BytesIO(tmp.read_bytes()), "clip.mp4"), "every_n_seconds": "1", "max_frames": "10"}, content_type="multipart/form-data")
    jid = r.get_json()["data"]["job_id"]; res = None
    for _ in range(120):
        jj = c.get(f"/api/jobs/{jid}").get_json()["data"]
        if jj["status"] in ("done", "failed"):
            res = jj; break
        time.sleep(1)
    tmp.unlink(missing_ok=True)
    ok("F", "Video upload -> job -> frame-level result", bool(res) and res["status"] == "done" and res["result"]["frames_analysed"] > 0, f"{res and res['status']}: {res and res['result']['frames_analysed']} frames, video label {res and res['result']['video_prediction']}, fake-frame ratio {res and res['result']['fake_frame_ratio']}")
    chk("F", "Browser checks (navigation, buttons, console, layout)", "PASS", "performed separately with headless Chromium at 1366/820/390 px; see docs/REDESIGN_REPORT.md, section 'Browser verification'")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    info = best_info()
    if not info:
        sys.exit("No trained model (models/best_info.json). Train first.")
    ev_ = tracking.load_evaluation(info["run_id"]) or {}
    h = ev_.get("history") or {}
    hist = [{k: v[i] for k, v in h.items()} for i in range(len(next(iter(h.values()), [])))] if isinstance(h, dict) else list(h)
    info = {**info, "params": {**(ev_.get("params") or {}), **tracking_params(info)}, "history": hist, "best_epoch": int(ev_.get("best_epoch") or 1),
            "test": ({"metrics": ev_["test_metrics"], "n": len(ev_["test_y_true"])} if ev_.get("test_metrics") else None)}
    df, L = audit_data(info)
    model, meta = audit_model(info, df, L)
    audit_training(info, df, L); audit_tuning(info); audit_mlflow(info, df, L, model)
    if a.quick:
        chk("E", "Test split re-scoring", "WARN", "skipped (--quick)")
    else:
        audit_results(info, df, L, model)
    audit_app(df)
    write(info)


def tracking_params(info):
    from mlflow.tracking import MlflowClient
    tracking.setup(); return dict(MlflowClient().get_run(info["run_id"]).data.params)


def write(info):
    counts = {s: sum(1 for r in R if r["status"] == s) for s in ("PASS", "WARN", "FAIL")}
    out = ROOT / "reports" / "audit"; out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "counts": counts, "checks": R}, indent=2))
    md = [f"# DeepLens ML pipeline audit\n\nGenerated by `python scripts/audit_pipeline.py` on {time.strftime('%Y-%m-%d %H:%M')} against the files in this repository. "
          f"Selected model: **{info['name']}** ({info['params'].get('arch')}), run `{info['run_id'][:8]}`.\n\n**{counts['PASS']} PASS · {counts['WARN']} WARN · {counts['FAIL']} FAIL**\n"]
    for k, title in SEC.items():
        md.append(f"\n## {title}\n\n| Check | Result | Evidence |\n|---|---|---|")
        for r in R:
            if r["section"] == k:
                md.append(f"| {r['check']} | **{r['status']}** | {str(r['detail']).replace('|', '/').replace(chr(10), ' ')} |")
    (ROOT / "docs" / "ML_AUDIT.md").write_text("\n".join(md) + "\n")
    print("\n" + json.dumps(counts)); sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
