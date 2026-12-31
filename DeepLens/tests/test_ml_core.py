"""Unit + integration tests for the machine-learning core (dataset, DataLoader, model, training loop, tuning, MLflow)."""
import json
import cv2, numpy as np, pandas as pd, pytest, torch
import config
from deeplens import dataset as ds, model as M, train as T, tuning, registry, tracking
from conftest import write_smoke_images


def _img(path, color=100, size=48, noise=None):
    a = np.full((size, size, 3), color, np.uint8)
    if noise is not None: a = np.random.default_rng(noise).integers(0, 255, a.shape, dtype=np.uint8)
    cv2.imwrite(str(path), a)


# ============================================================ dataset
def test_empty_folders_are_not_a_dataset(workspace):
    (config.DATA_RAW / "REAL").mkdir(parents=True); (config.DATA_RAW / "FAKE").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="No images found"):
        ds.index_dataset()


def test_group_inference():
    from pathlib import Path
    assert ds.group_of("REAL", Path("1000 (7).jpg")) == "REAL/1000" and ds.group_of("FAKE", Path("vid1/f.jpg")) == "FAKE/vid1" and ds.group_of("REAL", Path("a.png")) == "REAL/a"


def test_validation_rejects_bad_files(workspace):
    r, f = config.DATA_RAW / "REAL", config.DATA_RAW / "FAKE"; r.mkdir(parents=True); f.mkdir(parents=True)
    _img(r / "ok1.png", noise=1); _img(r / "tiny.png", size=8, noise=2); (r / "broken.jpg").write_bytes(b"not an image")
    _img(r / "dupA.png", noise=3); (r / "dupB.png").write_bytes((r / "dupA.png").read_bytes())          # exact duplicate
    _img(r / "conflict.png", noise=4); (f / "conflict.png").write_bytes((r / "conflict.png").read_bytes())  # same pixels, both labels
    _img(f / "fake1.png", noise=5)
    man, rej = ds.validate_images(ds.index_dataset())
    reasons = dict(zip(rej.path.map(lambda p: p.split("/")[-1]), rej.reason))
    assert "too small" in reasons["tiny.png"] and "corrupted" in reasons["broken.jpg"] and "label conflict" in reasons["conflict.png"]
    assert rej.reason.str.contains("exact duplicate").sum() == 1                                  # exactly one of dupA/dupB is dropped, one copy kept
    kept = set(man.path.map(lambda p: p.split("/")[-1])); assert {"ok1.png", "fake1.png"} <= kept and len(kept & {"dupA.png", "dupB.png"}) == 1 and "conflict.png" not in kept


def _fake_df(n_groups=40, per=5):
    rows = [{"path": f"x/{l}/{g}_{i}.png", "label": l, "group": f"{l}/{g}", "sha1": f"{l}{g}{i}"} for l in (0, 1) for g in range(n_groups) for i in range(per)]
    return pd.DataFrame(rows)


def test_group_split_no_leakage_reproducible_and_balanced():
    df = _fake_df(); a = ds.group_split(df, seed=1); b = ds.group_split(df, seed=1); c = ds.group_split(df, seed=2)
    assert a.split.tolist() == b.split.tolist() and a.split.tolist() != c.split.tolist()
    assert (a.groupby("group")["split"].nunique() == 1).all()                    # a group never spans two splits
    for l in (0, 1):
        n = (a.label == l).sum(); assert abs((a[(a.label == l) & (a.split == "test")].shape[0]) / n - 0.15) < 0.06
        assert all(((a.label == l) & (a.split == s)).sum() > 0 for s in ("train", "val", "test"))         # stratified per class
    bad = a.copy(); bad.loc[bad.group == bad.group.iloc[0], "split"] = ["train", "test", "val", "train", "test"]
    with pytest.raises(AssertionError): ds.assert_no_leakage(bad)


def test_split_needs_enough_groups():
    with pytest.raises(ValueError, match="source group"): ds.group_split(_fake_df(n_groups=2))


def test_class_weights_and_subsample():
    w = ds.class_weights([0] * 90 + [1] * 10); assert w[1] > w[0] and abs(w[0] * 90 - w[1] * 10) < 1e-6
    df = ds.group_split(_fake_df()); s = ds.subsample(df, 20)
    assert (s[s.split == "train"].groupby("label").size() == 20).all() and set(s.split) == {"train", "val", "test"}


def test_dataloader_shapes_and_shuffling(workspace):
    write_smoke_images(30); ds.prepare()
    L = ds.make_loaders(ds.load_splits(), batch_size=8, img_size=32, aug_strength=0.5)
    x, y = next(iter(L["train"]))
    assert list(x.shape) == [8, 3, 32, 32] and x.dtype == torch.float32 and list(y.shape) == [8] and set(y.tolist()) <= {0, 1}
    assert isinstance(L["train"].sampler, torch.utils.data.RandomSampler) and isinstance(L["val"].sampler, torch.utils.data.SequentialSampler)
    order = lambda dl: [int(v) for _, yy in dl for v in yy]
    assert order(L["val"]) == order(L["val"])                                    # evaluation order is deterministic
    t1, t2 = order(L["train"]), order(L["train"]); assert t1 != t2 and sorted(t1) == sorted(t2)      # training order is reshuffled each epoch
    a = L["val"].dataset[0][0]; b = L["val"].dataset[0][0]; assert torch.equal(a, b)                  # no augmentation outside training


def test_weighted_sampler_balances_classes(workspace):
    write_smoke_images(30); ds.prepare(); df = ds.load_splits()
    tr = df[df.split == "train"]; drop = tr[tr.label == 1].index[: int((tr.label == 1).sum() * 0.7)]; df = df.drop(drop)       # make FAKE rare
    L = ds.make_loaders(df, 16, 32, balance="sampler"); ys = np.concatenate([yy.numpy() for _, yy in L["train"]])
    assert 0.35 < ys.mean() < 0.65


def test_splits_use_portable_relative_paths(trained):
    df = ds.load_splits(); assert not df.path.str.contains(":").any() and df.path.str.startswith("data/raw").all()


# ============================================================ model
@pytest.mark.parametrize("arch", config.ARCHS)
def test_model_shapes(arch):
    m = M.build_model(arch, pretrained=False); s = M.trace_shapes(m, batch=4, size=64)
    assert s["input"] == [4, 3, 64, 64] and s["features"][0] == 4 and s["features"][2:] == [2, 2] and s["pooled"] == [4, s["features"][1]] and s["logits"] == [4, 2]
    m.eval(); p = torch.softmax(m(torch.randn(4, 3, 64, 64)), 1); assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)


def test_pretrained_optional_with_honest_fallback(monkeypatch):
    def boom(arch, features): raise OSError("no internet")
    monkeypatch.setattr(M, "_load_pretrained", boom)
    for arch in config.ARCHS:
        m = M.build_model(arch, pretrained=True); assert m.pretrained_loaded is False         # reported, not hidden
        assert M.build_model(arch, pretrained=False).pretrained_loaded is False


def test_pretrained_weight_mapping_is_exact_or_refuses():
    """timm-style weights are mapped by order and shape onto torchvision backbones. Build a fake 'timm' state dict by renaming a real one, load it,
    and verify identical outputs; a layout mismatch must raise instead of loading wrong weights."""
    for arch in config.ARCHS:
        src = M.build_model(arch, False, 0.0).eval()
        sd = {f"x{i}.{k.rsplit('.', 1)[-1]}": v.clone() for i, (k, v) in enumerate(src.features.state_dict().items())}      # unrecognisable names, same order
        sd[M._HEAD_PREFIX[arch][0] + "weight"] = torch.zeros(3, 3)                                                              # an ImageNet head that must be ignored
        dst = M.build_model(arch, False, 0.0).eval(); dst.features.load_state_dict(M._map_timm(sd, dst.features, arch), strict=True)
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad(): assert torch.allclose(src.features(x), dst.features(x), atol=1e-6), arch
        bad = dict(sd); bad.pop(next(k for k in bad if k.startswith("x1.")))
        with pytest.raises(ValueError): M._map_timm(bad, dst.features, arch)


def test_checkpoint_roundtrip(tmp_path):
    m = M.build_model("mobilenet_v3_small", False, 0.3).eval(); M.save_checkpoint(m, tmp_path / "c.pt", {"arch": "mobilenet_v3_small", "dropout": 0.3})
    m2, meta = M.load_checkpoint(tmp_path / "c.pt", torch.device("cpu")); x = torch.randn(2, 3, 64, 64)
    with torch.no_grad(): assert torch.allclose(m(x), m2(x), atol=1e-6)
    assert meta["arch"] == "mobilenet_v3_small"


def test_gradcam_shape_and_range():
    from deeplens.gradcam import GradCAM
    m = M.build_model("resnet18", False).eval(); cam = GradCAM(m)
    try:
        c = cam(torch.randn(1, 3, 64, 64)); assert c.shape == (64, 64) and 0 <= c.min() <= c.max() <= 1
    finally: cam.remove()


def test_device_is_cpu_or_cuda():
    assert config.DEVICE.type in ("cpu", "cuda")


# ============================================================ training loop
def _tiny_loader():
    torch.manual_seed(0); x = torch.randn(16, 3, 32, 32); y = torch.tensor([0, 1] * 8); x[y == 1] += 0.8
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16)


def test_training_reduces_loss_and_modes():
    m = M.build_model("mobilenet_v3_small", False, 0.0); dl = _tiny_loader(); crit = torch.nn.CrossEntropyLoss(); opt = T.make_optimizer("adam", m.parameters(), 1e-3, 0.0); dev = torch.device("cpu")
    before = {k: v.clone() for k, v in m.state_dict().items()}; losses = []
    for _ in range(25): losses.append(T.train_one_epoch(m, dl, crit, opt, dev)[0])
    assert m.training and losses[-1] < losses[0] * 0.6 and any(not torch.equal(before[k], v) for k, v in m.state_dict().items())


def test_validation_never_updates_parameters():
    m = M.build_model("mobilenet_v3_small", False, 0.5); dl = _tiny_loader(); crit = torch.nn.CrossEntropyLoss()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    a = T.validate(m, dl, crit, torch.device("cpu")); b = T.validate(m, dl, crit, torch.device("cpu"))
    assert not m.training and all(torch.equal(before[k], v) for k, v in m.state_dict().items())       # eval mode + no_grad: weights and BN stats untouched
    assert a[0] == b[0]                                                                                # dropout is off: validation is deterministic
    assert all(p.grad is None for p in m.parameters())


def test_optimizers_and_scheduler_names():
    m = M.build_model("mobilenet_v3_small", False)
    for n, cls in (("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW), ("sgd", torch.optim.SGD)): assert isinstance(T.make_optimizer(n, m.parameters(), 1e-3, 1e-4), cls)
    with pytest.raises(ValueError): T.make_optimizer("rmsprop", m.parameters(), 1e-3, 0)


def test_early_stopping_and_best_checkpoint(workspace):
    write_smoke_images(30); ds.prepare()
    r = T.train(dict(name="es", arch="mobilenet_v3_small", epochs=10, lr=0.0, patience=1, img_size=32, pretrained=False, batch_size=16))     # lr 0 => no improvement
    ev = json.loads((config.REPORTS_DIR / r["run_id"] / "evaluation.json").read_text())
    assert r["early_stopped"] is True and len(ev["history"]["train_loss"]) == 2 and r["best_epoch"] == 1 and (config.CHECKPOINT_DIR / f"{r['run_id']}.pt").exists()
    assert ev["test_metrics"] is None, "training must never evaluate the test split"


# ============================================================ tuning + MLflow (real runs on isolated smoke data)
def test_search_is_reproducible():
    a, b, c = tuning.sample_configs(6, 42), tuning.sample_configs(6, 42), tuning.sample_configs(6, 7)
    assert a == b and a != c and len({json.dumps(x, sort_keys=True) for x in a}) == 6 and all(x["arch"] in config.ARCHS for x in a)


def test_dataset_statistics_match_disk(trained):
    st = trained["stats"]; df = ds.load_splits()
    assert st["total_images"] == len(df) == 120 and st["real"] + st["fake"] == 120 and sum(sum(v.values()) for v in st["per_split"].values()) == 120
    assert st["data_kind"] == "smoke_test" and st["rejected"]["total"] == 0 and st["formats"] == {"png": 120}
    ds.assert_no_leakage(df)


def test_all_runs_logged_with_params_metrics_artifacts(trained):
    from mlflow.tracking import MlflowClient
    import mlflow; mlflow.set_tracking_uri(config.TRACKING_URI); c = MlflowClient(); runs = tracking.runs_df()
    assert len(runs) == 3 and (runs.status == "FINISHED").all()
    need = {"arch", "lr", "batch_size", "optimizer", "loss", "weight_decay", "dropout", "seed", "img_size", "epochs_max", "pretrained_loaded", "n_train", "n_val", "n_test", "scheduler", "dataset_fingerprint"}
    for rid in runs.run_id:
        r = c.get_run(rid); assert need <= set(r.data.params), need - set(r.data.params)
        for k in ("train_loss", "val_loss", "train_accuracy", "val_accuracy", "val_precision", "val_recall", "val_f1", "learning_rate"):
            h = c.get_metric_history(rid, k); assert len(h) == int(r.data.metrics["epochs_run"]) and [m.step for m in h] == list(range(len(h))), k    # epoch-level, correct steps
        assert {"training_duration_s", "best_val_f1", "best_epoch"} <= set(r.data.metrics)
        arts = {a.path.split("/")[-1] for a in c.list_artifacts(rid, "evaluation")}
        assert {"model_config.json", "training_curves.png", "confusion_matrix_validation.png", "roc_curve_validation.png", "classification_report_validation.txt", "dataset_metadata.json", "evaluation.json"} <= arts
        assert r.data.tags["data_kind"] == "smoke_test"


def test_selection_uses_validation_only_and_test_evaluated_once(trained):
    rep = trained["report"]; runs = rep["runs"]
    best = max(runs, key=lambda r: (r["val_f1"], -r["val_loss"])); assert rep["best_run_id"] == best["run_id"] and rep["test_set_used_for_selection"] is False
    assert registry.select_best_run()["run_id"] == rep["best_run_id"]
    from mlflow.tracking import MlflowClient; c = MlflowClient()
    for r in runs:
        ev = json.loads((config.REPORTS_DIR / r["run_id"] / "evaluation.json").read_text()); m = c.get_run(r["run_id"]).data.metrics
        if r["run_id"] == rep["best_run_id"]:
            assert ev["test_metrics"] and m["test_f1"] == pytest.approx(ev["test_metrics"]["f1"]) and c.get_run(r["run_id"]).data.tags["test_evaluated"] == "true"
        else:
            assert ev["test_metrics"] is None and not any(k.startswith("test_") for k in m), "non-selected runs must never be tested"
    info = json.loads((config.MODELS_DIR / "best_info.json").read_text()); assert info["run_id"] == rep["best_run_id"] and info["test"] and "test split not used" in info["selection_rule"]
    assert config.BEST_CKPT.exists() and json.loads((config.MODELS_DIR / "model_config.json").read_text())["classes"] == ["REAL", "FAKE"]


def test_registry_champion_and_logged_model_matches_checkpoint(trained):
    import mlflow; from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(config.TRACKING_URI); mv = MlflowClient().get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
    assert mv.run_id == trained["report"]["best_run_id"]
    model, meta, src = registry.load_champion(torch.device("cpu"), "auto"); assert src.startswith("mlflow registry") and meta["arch"] and meta["img_size"] == 48
    ck, _ = M.load_checkpoint(config.BEST_CKPT, torch.device("cpu")); x = torch.randn(3, 3, 48, 48)
    with torch.no_grad(): assert torch.allclose(model.eval()(x), ck(x), atol=1e-5)               # the logged model IS the selected checkpoint
    assert registry.load_champion(torch.device("cpu"), "checkpoint")[2].startswith("local checkpoint")


def test_live_prediction_from_logged_model(trained):
    from deeplens.inference import Detector
    d = Detector("mlflow"); path = sorted((config.DATA_RAW / "FAKE").glob("*.png"))[0]
    p = d.predict_image_bytes(path.read_bytes()); assert p.label in ("REAL", "FAKE") and abs(p.real_prob + p.fake_prob - 1) < 1e-5 and p.cam.shape == (48, 48)
    assert d.source.startswith("mlflow registry") and d.mode == "whole_image" and p.label == ("FAKE" if p.fake_prob >= .5 else "REAL")


def test_hyperparameter_effects_and_report_files(trained):
    rep = trained["report"]; eff = rep["hyperparameter_effects"]
    assert set(eff) == set(tuning.SPACE) and all(0 <= v["mean_val_f1"] <= 1 for hp in eff.values() for v in hp.values()) and rep["n_experiments"] == 3
    assert (config.TUNING_DIR / "tuning_report.json").exists() and "Experiments executed" in (config.TUNING_DIR / "tuning_report.md").read_text()
