> **Note:** model figures in this document describe the previous champion (MobileNetV3-Small, scratch-trained). The deployed model is now EfficientNet-B0 with ImageNet weights - see `docs/EVALUATION.md`.

# DeepLens — university viva guide
Everything below refers to the **actual code** in this repository (excerpts are copied from the source files). Commands are for Windows PowerShell 5.1.
Where a number depends on a real training run on your dataset, this guide tells you where to read it (it does **not** contain invented results).

---
## A. Data and Model (1 mark)

### Dataset and DataLoader — what they are
* A PyTorch **`Dataset`** knows how to fetch *one* sample: `__len__` (how many) and `__getitem__(i)` (the i-th image tensor and its label).
* A **`DataLoader`** wraps a Dataset and produces **batches**: it groups samples, optionally shuffles, and can use worker processes.
`deeplens/dataset.py` → `ImageDataset`
```python
    class ImageDataset(Dataset):
        """Returns (tensor [3, S, S] float32, label int). Loads from disk lazily: nothing is held in memory but the file list."""
        def __init__(self, df: pd.DataFrame, train: bool, img_size: int = config.IMG_SIZE, aug_strength: float = 0.5,
                     mean=config.MEAN, std=config.STD, seed: int = config.SEED):
            self.df = df.reset_index(drop=True); self.train = train; self.size = img_size
            self.strength = aug_strength; self.mean, self.std = mean, std; self.seed = seed; self.rng = random.Random(seed)
        def __len__(self): return len(self.df)
        def __getitem__(self, i):
            r = self.df.iloc[i]
            bgr = cv2.imread(str(resolve(r["path"])))
            if bgr is None:
                raise IOError(f"Unreadable image: {r['path']}")
            rgb = pp.prepare_whole(bgr, self.size)          # resize to S x S (same function used at inference)
            if self.train:
                rgb = augment(rgb, self.strength, self.rng)
            return torch.from_numpy(pp.normalize_rgb(rgb, self.mean, self.std)), int(r["label"])
```

`deeplens/dataset.py` → `make_loaders`
```python
    def make_loaders(df: pd.DataFrame, batch_size: int = 32, img_size: int = config.IMG_SIZE, aug_strength: float = 0.5,
                     balance: str = "weights", num_workers: int = 0, seed: int = config.SEED) -> dict:
        """train / val / test DataLoaders.  train: shuffled (or class-balanced sampler); val & test: fixed order, no augmentation.
        On Windows keep num_workers=0 (default) - worker processes are slow to start there."""
        gen = torch.Generator(); gen.manual_seed(seed)
        out = {}
        for s in ("train", "val", "test"):
            part = df[df.split == s]
            if len(part) == 0:
                raise ValueError(f"The '{s}' split is empty; check the dataset and splits.csv.")
            ds = ImageDataset(part, s == "train", img_size, aug_strength, seed=seed)
            kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=bool(torch.cuda.is_available()))
            if num_workers > 0:
                kw.update(worker_init_fn=_seed_worker, persistent_workers=True)
            if s == "train":
                if balance == "sampler":
                    cw = np.array(class_weights(part.label.values)); w = cw[part.label.values]
                    out[s] = DataLoader(ds, sampler=WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(part), generator=gen), **kw)
                else:
                    out[s] = DataLoader(ds, shuffle=True, generator=gen, **kw)
            else:
                out[s] = DataLoader(ds, shuffle=False, **kw)
        return out
```

* Training loader: `shuffle=True` (a different order every epoch) and augmentation. Validation/test loaders: `shuffle=False` (a fixed order) and **no augmentation**, so evaluation is repeatable. (`tests/test_ml_core.py::test_dataloader_shapes_and_shuffling` proves both.)
* `num_workers=0` is the default because worker processes start slowly on Windows.

### Train / validation / test and how leakage is prevented
| Split | Used for | Never used for |
|---|---|---|
| train (70 %) | updating the weights | — |
| validation (15 %) | early stopping, learning-rate scheduling, choosing hyper-parameters and the best checkpoint | updating weights |
| test (15 %) | **one** final evaluation of the already-selected model | any decision |

*Leakage* = the same (or nearly the same) image on both sides of a split, which inflates scores. DeepLens prevents it by: (1) removing exact duplicates (SHA-1) and label conflicts, (2) splitting **by source group** (sub-folder or the prefix of `name (n).jpg`), so related images stay together, (3) a fixed seed (reproducible), and (4) `assert_no_leakage` after every split.
`deeplens/dataset.py` → `group_split`
```python
def group_split(df: pd.DataFrame, val: float = 0.15, test: float = 0.15, seed: int = config.SEED) -> pd.DataFrame:
    """Reproducible split by source group, stratified per class, filled by IMAGE counts. A group never spans two splits."""
    rng = random.Random(seed)
    df = df.copy(); assign_all: dict = {}
    for label, sub in df.groupby("label"):
        sizes = sub.groupby("group").size().to_dict(); groups = sorted(sizes); rng.shuffle(groups)
        total = len(sub)
        if len(groups) < 3:
            raise ValueError(f"Class {config.CLASSES[label]} has only {len(groups)} source group(s); need >= 3 for a grouped split.")
        want = {"test": round(total * test), "val": round(total * val)}; got = {"test": 0, "val": 0}; assign = {}
        for g in groups:                                     # fill test, then val, remainder -> train
            for s in ("test", "val"):
                if got[s] < want[s] and sizes[g] <= max(1, want[s]) * 1.5 + 1:
                    assign[g] = s; got[s] += sizes[g]; break
        if not any(v == "test" for v in assign.values()): assign[groups[0]] = "test"
        if not any(v == "val" for v in assign.values()): assign[groups[1]] = "val"
        assign_all.update(assign)
    df["split"] = df["group"].map(assign_all).fillna("train")      # one vectorised pass (fast for 100k+ images)
    assert_no_leakage(df)
    return df
```

`deeplens/dataset.py` → `assert_no_leakage`
```python
def assert_no_leakage(df: pd.DataFrame):
    per = df.groupby("group")["split"].nunique()
    bad = per[per > 1]
    if len(bad):
        raise AssertionError(f"Data leakage: {len(bad)} groups span multiple splits.")
    if "sha1" in df.columns:
        per = df.groupby("sha1")["split"].nunique()
        if (per > 1).any():
            raise AssertionError("Data leakage: identical images appear in several splits.")
```


### From file to model: images → tensors → batches
1. `cv2.imread` → `H × W × 3` uint8 array (BGR) → converted to RGB.
2. `prepare_whole` resizes the **whole image** to `S × S` (S = 224 by default; 32-pixel CIFAKE images are enlarged).
3. `normalize_rgb`: ÷255, then `(x − mean) / std` with the ImageNet statistics (what the pretrained backbones expect), channels first → `3 × S × S`.
4. The DataLoader stacks 32 of them → **`[32, 3, 224, 224]`** = [batch, channels (RGB), height, width].
5. The model returns **logits `[32, 2]`** = [batch, class scores]; class 0 = REAL, class 1 = FAKE; `softmax` gives probabilities that sum to 1.

Real output of `python scripts/verify_shapes.py` (forward passes executed, no pretrained weights needed):
```
mobilenet_v3_small   params= 0.93M  input [32, 3, 224, 224] -> features [32, 576, 7, 7] -> pooled [32, 576] -> logits [32, 2]
resnet18             params=11.18M  input [32, 3, 224, 224] -> features [32, 512, 7, 7] -> pooled [32, 512] -> logits [32, 2]
efficientnet_b0      params= 4.01M  input [32, 3, 224, 224] -> features [32, 1280, 7, 7] -> pooled [32, 1280] -> logits [32, 2]
softmax rows sum to 1: True | probs shape [32, 2]
```
`deeplens/model.py` → `DeepLensNet`
```python
class DeepLensNet(nn.Module):
    def __init__(self, arch: str = config.DEFAULT_ARCH, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.arch = arch
        self.features, channels, self.pretrained_loaded = _backbone(arch, pretrained)   # feature extraction layers
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(channels, 2))  # classification head -> 2 logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B,3,S,S] -> [B,2]
        f = self.features(x)
        return self.classifier(torch.flatten(self.pool(f), 1))
```


### Why this architecture and loss?
* **Transfer learning**: ImageNet-pretrained CNNs already detect edges/textures, so far fewer images and epochs are needed. Pretrained weights are *optional* (`--no-pretrained`; if the download fails, training falls back to random initialisation and logs `pretrained_loaded=False`).
* **ResNet-18** (default): 11.2 M parameters, robust and quick on CPU; **MobileNetV3-Small**: 0.93 M, fastest; **EfficientNet-B0**: 4.0 M, accurate but slower on CPU. They are compared in the tuning runs rather than assumed.
* **Cross-entropy loss** is the standard loss for 2-class classification from logits; it combines `log_softmax` and negative log-likelihood. Class **weights** (inverse frequency) compensate for imbalance; optional **label smoothing** reduces over-confidence.

---
## B. Training loop (1 mark)
`deeplens/train.py` → `train_one_epoch`
```python
def train_one_epoch(model, loader, crit, opt, device, scaler=None, use_amp=False):
    """One pass over the training set. The classic PyTorch step: zero_grad -> forward -> loss -> backward -> step."""
    model.train()                                            # enables dropout / batch-norm updates
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()                                      # 1. clear gradients from the previous batch
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)                                   # 2. forward pass: [B,3,S,S] -> logits [B,2]
            loss = crit(out, y)                              # 3. loss between logits and labels
        if scaler is not None:
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else:
            loss.backward()                                  # 4. back-propagation: d(loss)/d(parameters)
            opt.step()                                       # 5. parameter update
        total += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
    return total / n, correct / n
```

| Step | Why |
|---|---|
| `model.train()` | switches on training behaviour: **Dropout** is active and **BatchNorm** updates its running statistics |
| `optimizer.zero_grad()` | PyTorch *accumulates* gradients; without clearing, each batch would add to the previous one |
| forward pass `model(x)` | computes logits `[B, 2]` and builds the autograd graph |
| `criterion(out, y)` | one scalar: how wrong the predictions are |
| `loss.backward()` | back-propagation: computes d(loss)/d(parameter) for every weight |
| `optimizer.step()` | moves every weight a small step against its gradient (Adam / AdamW / SGD) |

`deeplens/train.py` → `validate`
```python
def validate(model, loader, crit, device):
    model.eval()                                             # dropout off, batch-norm uses running statistics
    total, correct, n, ps, ys = 0.0, 0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device); out = model(x); loss = crit(out, y)
        total += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        ps.append(torch.softmax(out, 1)[:, 1].cpu().numpy()); ys.append(y.cpu().numpy())
    return total / n, correct / n, np.concatenate(ys), np.concatenate(ps)
```

* `model.eval()` turns Dropout off and makes BatchNorm use its stored statistics, so predictions are deterministic.
* `torch.no_grad()` (the decorator) stops building the autograd graph: faster, less memory, and **no gradients, so validation can never change the weights**. (`test_validation_never_updates_parameters` checks that weights, BN statistics and gradients are untouched.)
* Around this loop `train()` adds: class-weighted loss, learning-rate scheduler (`ReduceLROnPlateau` on validation loss), **early stopping** on validation F1, best-checkpoint saving by **validation** F1, fixed random seeds, optional mixed precision (only on CUDA), and per-epoch logging of loss, accuracy, precision, recall, F1, learning rate and epoch time to MLflow.

---
## C. Hyper-parameter tuning (1 mark)
Search space (`deeplens/tuning.py`) and the reasoning:
| Hyper-parameter | Values | Why |
|---|---|---|
| architecture | mobilenet_v3_small, resnet18, efficientnet_b0 | trade-off of accuracy, size and CPU speed |
| learning rate | 1e-3, 3e-4, 1e-4 | log-spaced around the usual Adam/AdamW range; too high diverges, too low is slow |
| batch size | 16, 32, 64 | fits CPU memory; larger batches give smoother gradients and better BatchNorm statistics |
| optimizer | adam, adamw, sgd (momentum 0.9, Nesterov) | adaptive vs. decoupled weight decay vs. classic |
| weight decay | 0, 1e-4, 1e-2 | none / mild / strong L2 regularisation |
| dropout | 0.2, 0.5 | light vs. heavy regularisation of the head |
| epochs | fixed per search (e.g. 6) with early stopping | early stopping picks the useful number automatically |

`python scripts/tune.py --trials 8 --epochs 6 --img-size 96 --subset 3000` draws **8 unique configurations** with a seeded random search (same seed → same trials), trains each as a separate MLflow run, and writes `reports/tuning/tuning_report.md/json`.
`deeplens/tuning.py` → `run_search`
```python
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
```

* **Selection rule:** highest **validation F1** (ties: lowest validation loss). F1 balances precision and recall, which matters if the classes are not perfectly balanced.
* **The test set is not used for selection.** It is evaluated **once**, for the selected model only (`final_test_evaluation`); non-selected runs have *no* test metrics (`test_selection_uses_validation_only_and_test_evaluated_once` enforces it).
* **How many experiments were executed?** Read `n_experiments` in `reports/tuning/tuning_report.json` (or the Experiments page). I cannot state a number for *your* real data because no real dataset was available when this was built.

Format of the comparison report (example from the **synthetic smoke test, NOT a real result**):
```
# DeepLens hyper-parameter experiment report
_Generated 2026-12-06T17:41:03_  
**Experiments executed:** 3  
**Selection:** validation F1 (tie: validation loss); test set used for selection: **False**  
**Best run:** `trial-01` (3d463544)

| rank | run | arch | lr | batch | optimizer | wd | dropout | best epoch | val F1 | val loss | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | trial-01 | resnet18 | 0.0003 | 16 | sgd | 0.0001 | 0.2 | 2 | 0.8000 | 0.6266 | 6 |
| 2 | trial-03 | mobilenet_v3_small | 0.0001 | 64 | sgd | 0.0 | 0.5 | 1 | 0.0000 | 0.6932 | 1 |
| 3 | trial-02 | mobilenet_v3_small | 0.0001 | 64 | adam | 0.0001 | 0.2 | 1 | 0.0000 | 0.6932 | 1 |

## Mean validation F1 per hyper-parameter value (executed runs only)
- **arch**: resnet18 → 0.8000 (n=1), mobilenet_v3_small → 0.0000 (n=2)
- **lr**: 0.0003 → 0.8000 (n=1), 0.0001 → 0.0000 (n=2)
- **batch_size**: 16 → 0.8000 (n=1), 64 → 0.0000 (n=2)
- **optimizer**: sgd → 0.4000 (n=2), adam → 0.0000 (n=1)
- **weight_decay**: 0.0001 → 0.4000 (n=2), 0.0 → 0.0000 (n=1)
- **dropout**: 0.2 → 0.4000 (n=2), 0.5 → 0.0000 (n=1)
```

---
## D. MLflow tracking — demonstration script (1 mark)
1. **Run experiments:** `python scripts/tune.py --trials 8 --epochs 6 --img-size 96 --subset 3000`
2. **Open the UI:** `mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000` → http://localhost:5000 → experiment **DeepLens-AI-Image-Detection**.
3. **Compare runs:** tick several runs → *Compare* → parallel-coordinates/scatter/box plots; or use the table columns `best_val_f1`, `best_val_loss`, `training_duration_s`.
4. **Inspect parameters:** open a run → *Parameters* (arch, lr, batch_size, optimizer, weight_decay, dropout, seed, img_size, dataset fingerprint …).
5. **Training vs validation metrics:** run → *Model metrics* → select `train_loss`, `val_loss` (epoch-level charts); also `val_accuracy`, `val_f1`, `learning_rate`.
6. **Artifacts:** run → *Artifacts* → `evaluation/` (training_curves.png, confusion_matrix_validation.png, roc_curve_validation.png, classification_report_validation.txt, Grad-CAM samples, model_config.json, dataset_metadata.json) and the logged **model** with its signature and input example.
7. **Identify the best model:** it carries the tag `selected_best=true` and is registered as **Models → DeepLens-Detector → alias `champion`**; the selected run also has `test_*` metrics and `test_evaluated=true`.
8. **Load the logged model:**
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/DeepLens-Detector@champion")   # or "runs:/<run_id>/model"
```
9. **Live prediction:** website → *Image Detector* → upload an image. The page shows *Model source: mlflow registry …* (see `registry.load_champion`); or from Python: `from deeplens.inference import Detector; Detector("mlflow").predict_image_bytes(open("x.png","rb").read())`.
`deeplens/registry.py` → `load_champion`
```python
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
```

If MLflow is unavailable the same model is loaded from `models/best_model.pt` (source shown as *local checkpoint*), so predictions keep working.

---
## Likely examiner questions
* **Why a validation set *and* a test set?** Validation steers decisions (so it becomes slightly "used up"); test gives an unbiased estimate because nothing was tuned on it.
* **Why can accuracy mislead?** With imbalanced classes a model that always says the majority class scores high; precision/recall/F1 and class weights expose this.
* **What does Grad-CAM show?** Which regions raised the predicted class score (gradients of the class score w.r.t. the last conv feature maps). It is an interpretation, not proof.
* **Is 95 % confidence a 95 % probability?** No — softmax output of one model; can be over-confident out of distribution.
* **What if the image is from a generator the model never saw?** Performance may collapse; see the Dataset page limitations.
* **Overfitting signs?** Training loss keeps falling while validation loss rises; early stopping and dropout/weight decay address it.
