"""Dataset indexing, validation, leakage-safe splitting, class balancing and the PyTorch Dataset / DataLoaders.

Layout:   data/raw/REAL/**/*.jpg|png   data/raw/FAKE/**/*.jpg|png     (sub-folders / "name (n)" prefixes = source groups)
Outputs:  data/splits.csv   data/processed/{manifest.csv, rejected.csv, dataset_stats.json}
"""
from __future__ import annotations
import hashlib, json, random, re
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import config
from . import preprocessing as pp

IMG_PATTERNS = ("*.jpg", "*.jpeg", "*.png")
_GROUP_RE = re.compile(r"^(?P<g>.+?)[\s_\-]*\(\d+\)$")      # "1000 (7)" -> group "1000"


def class_dir(raw_dir: Path, cname: str) -> Path:
    """Find data/raw/<REAL|FAKE> case-insensitively (data/raw/real works too)."""
    raw_dir = Path(raw_dir)
    exact = raw_dir / cname
    if exact.exists() or not raw_dir.exists():
        return exact
    for child in raw_dir.iterdir():
        if child.is_dir() and child.name.lower() == cname.lower():
            return child
    return exact


def rel(path) -> str:
    """Path relative to the DeepLens home (portable across machines); absolute only if outside it."""
    try:
        return Path(path).resolve().relative_to(config.HOME).as_posix()
    except ValueError:
        return str(path)


def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else config.HOME / p


def group_of(cname: str, relpath: Path) -> str:
    """Source group of an image: its sub-folder if any, else the name prefix of 'prefix (n)', else the file itself."""
    if len(relpath.parts) > 1:
        gid = relpath.parts[0]
    else:
        m = _GROUP_RE.match(relpath.stem)
        gid = m.group("g") if m else relpath.stem
    return f"{cname}/{gid}"


def index_dataset(raw_dir: Path | None = None) -> pd.DataFrame:
    """Scan data/raw. Raises a clear error if no images exist (empty folders never count as a dataset)."""
    raw_dir = Path(raw_dir) if raw_dir else config.DATA_RAW      # resolved at call time
    rows = []
    for ci, cname in enumerate(config.CLASSES):
        cdir = class_dir(raw_dir, cname)
        if not cdir.exists():
            continue
        for pat in IMG_PATTERNS:
            for f in cdir.rglob(pat):
                rows.append({"path": rel(f), "label": ci, "group": group_of(cname, f.relative_to(cdir))})
    if not rows:
        raise FileNotFoundError(
            f"No images found under {raw_dir}. Put real images in data/raw/REAL and AI-generated images in data/raw/FAKE "
            "(see data/README.md: python scripts/import_dataset.py --source <folder>), then run scripts/prepare_dataset.py.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation / dedupe
def validate_images(df: pd.DataFrame, min_side: int = config.MIN_IMAGE_SIDE):
    """Decode every image. Returns (manifest, rejected). Rejects unreadable, too-small, exact duplicates and
    content that appears under BOTH labels (label conflict). Duplicates inherit nothing: only the first copy is kept."""
    ok_rows, rejected = [], []
    for r in df.itertuples():
        f = resolve(r.path)
        try:
            data = f.read_bytes()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except OSError as e:
            rejected.append({"path": r.path, "label": r.label, "reason": f"unreadable ({type(e).__name__})"}); continue
        if img is None or img.size == 0:
            rejected.append({"path": r.path, "label": r.label, "reason": "corrupted (cannot decode)"}); continue
        h, w = img.shape[:2]
        if min(h, w) < min_side:
            rejected.append({"path": r.path, "label": r.label, "reason": f"too small ({w}x{h})"}); continue
        ok_rows.append({"path": r.path, "label": r.label, "group": r.group, "sha1": hashlib.sha1(data).hexdigest(),
                        "width": w, "height": h, "format": f.suffix.lower().lstrip(".")})
    man = pd.DataFrame(ok_rows)
    if len(man):
        labels_per_hash = man.groupby("sha1")["label"].nunique()
        conflict = set(labels_per_hash[labels_per_hash > 1].index)
        for r in man[man.sha1.isin(conflict)].itertuples():
            rejected.append({"path": r.path, "label": r.label, "reason": "same pixels under both REAL and FAKE (label conflict)"})
        man = man[~man.sha1.isin(conflict)]
        dup = man.duplicated("sha1", keep="first")
        for r in man[dup].itertuples():
            rejected.append({"path": r.path, "label": r.label, "reason": "exact duplicate of another image"})
        man = man[~dup].reset_index(drop=True)
    return man, pd.DataFrame(rejected, columns=["path", "label", "reason"])


# ---------------------------------------------------------------- splitting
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


def assert_no_leakage(df: pd.DataFrame):
    per = df.groupby("group")["split"].nunique()
    bad = per[per > 1]
    if len(bad):
        raise AssertionError(f"Data leakage: {len(bad)} groups span multiple splits.")
    if "sha1" in df.columns:
        per = df.groupby("sha1")["split"].nunique()
        if (per > 1).any():
            raise AssertionError("Data leakage: identical images appear in several splits.")


def load_splits(csv=None) -> pd.DataFrame:
    csv = csv or config.SPLIT_CSV
    if not Path(csv).exists():
        raise FileNotFoundError("splits.csv missing. Run: python scripts/prepare_dataset.py")
    return pd.read_csv(csv)


def subsample(df: pd.DataFrame, per_class_train: int | None, seed: int = config.SEED) -> pd.DataFrame:
    """Optional CPU-friendly subset: at most `per_class_train` train images per class (val/test scaled by the same ratio)."""
    if not per_class_train:
        return df
    out = []
    for s, frac in (("train", 1.0), ("val", 0.3), ("test", 0.3)):
        for label in (0, 1):
            part = df[(df.split == s) & (df.label == label)]
            n = max(8, int(per_class_train * frac)) if s != "train" else per_class_train
            out.append(part.sample(min(n, len(part)), random_state=seed))
    return pd.concat(out).reset_index(drop=True)


def class_weights(labels) -> list[float]:
    """Inverse-frequency weights (n / (k * n_c)) so the rarer class contributes proportionally more to the loss."""
    labels = np.asarray(labels); n = len(labels); k = len(config.CLASSES)
    return [float(n / (k * max(1, int((labels == c).sum())))) for c in range(k)]


def dataset_stats(manifest: pd.DataFrame, rejected: pd.DataFrame, splits: pd.DataFrame, seed: int, ratios: dict, kind: str) -> dict:
    per = {s: {c: int(((splits.split == s) & (splits.label == i)).sum()) for i, c in enumerate(config.CLASSES)} for s in ("train", "val", "test")}
    return {"generated": datetime.now().isoformat(timespec="seconds"), "data_kind": kind, "seed": seed, "ratios": ratios,
            "total_images": int(len(splits)), "real": int((splits.label == 0).sum()), "fake": int((splits.label == 1).sum()),
            "per_split": per, "groups": int(splits["group"].nunique()),
            "formats": manifest["format"].value_counts().to_dict() if len(manifest) else {},
            "size_range": {"min_side": int(min(manifest.width.min(), manifest.height.min())) if len(manifest) else None,
                           "max_side": int(max(manifest.width.max(), manifest.height.max())) if len(manifest) else None,
                           "most_common": (f"{manifest.width.mode()[0]}x{manifest.height.mode()[0]}" if len(manifest) else None)},
            "rejected": {"total": int(len(rejected)), "by_reason": (rejected["reason"].str.replace(r"\s*\(.*\)", "", regex=True).value_counts().to_dict() if len(rejected) else {})},
            "class_weights_train": class_weights(splits[splits.split == "train"].label.values) if (splits.split == "train").any() else None}


def prepare(val: float = 0.15, test: float = 0.15, seed: int = config.SEED) -> dict:
    """Scan -> validate -> de-duplicate -> grouped split -> write splits.csv + manifest/rejected/dataset_stats. Returns the statistics."""
    df = index_dataset()
    man, rej = validate_images(df)
    if man.empty or man.label.nunique() < 2:
        raise ValueError("Need valid images in BOTH data/raw/REAL and data/raw/FAKE.")
    splits = group_split(man, val, test, seed)
    kind = "smoke_test" if config.SMOKE_MARKER.exists() else "real"
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True); config.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    splits[["path", "label", "group", "split", "sha1"]].to_csv(config.SPLIT_CSV, index=False)
    man.to_csv(config.DATA_PROCESSED / "manifest.csv", index=False); rej.to_csv(config.DATA_PROCESSED / "rejected.csv", index=False)
    stats = dataset_stats(man, rej, splits, seed, {"train": round(1 - val - test, 2), "val": val, "test": test}, kind)
    (config.DATA_PROCESSED / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def index_extracted(root: Path | None = None) -> pd.DataFrame:
    """Index data/datasets/extracted/{train,validation,test}/{REAL,FAKE}. Rows are ordered test -> validation -> train so that
    when the same pixels appear in several splits the copy in the *evaluation* split is kept and the training copy is dropped."""
    root = Path(root) if root else config.EXTRACTED_DIR
    rows = []
    for s in ("test", "validation", "train"):
        for ci, cname in enumerate(config.CLASSES):
            d = root / s / cname
            if d.exists():
                for pat in IMG_PATTERNS:
                    for f in d.rglob(pat):
                        g = group_of(cname, f.relative_to(d))                        # the dataset's own split is authoritative:
                        rows.append({"path": rel(f), "label": ci, "group": f"{s}/{g}", "split": "val" if s == "validation" else s})
    if not rows:
        raise FileNotFoundError(f"No images under {root}. Run: python scripts/download_dataset.py")
    return pd.DataFrame(rows)


def prepare_extracted(seed: int = config.SEED, root: Path | None = None) -> dict:
    """Like prepare(), but keeps the train/validation/test folders produced by deeplens.acquire. Corrupted/tiny images, exact
    duplicates (also across splits) and label conflicts are excluded and listed in rejected.csv; the split folders are never mixed."""
    df = index_extracted(root)
    man, rej = validate_images(df.drop(columns=["split"]))
    if man.empty or man.label.nunique() < 2:
        raise ValueError("Need valid images in BOTH REAL and FAKE.")
    man = man.merge(df[["path", "split"]], on="path", how="left")
    for s in ("train", "val", "test"):
        for ci, cname in enumerate(config.CLASSES):
            if not ((man.split == s) & (man.label == ci)).any():
                raise ValueError(f"Split '{s}' has no valid {cname} images after validation.")
    assert_no_leakage(man)
    kind = "smoke_test" if config.SMOKE_MARKER.exists() else "real"
    n = len(man); ratios = {s: round(float((man.split == s).sum()) / n, 3) for s in ("train", "val", "test")}
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True); config.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    man[["path", "label", "group", "split", "sha1"]].to_csv(config.SPLIT_CSV, index=False)
    man.to_csv(config.DATA_PROCESSED / "manifest.csv", index=False); rej.to_csv(config.DATA_PROCESSED / "rejected.csv", index=False)
    stats = dataset_stats(man, rej, man, seed, ratios, kind); stats["source"] = "data/datasets/extracted (dataset's own splits)"
    (config.DATA_PROCESSED / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


# ---------------------------------------------------------------- augmentation + torch Dataset
def augment(rgb: np.ndarray, strength: float, rng: random.Random) -> np.ndarray:
    """Mild, label-preserving augmentation (strength 0..1): flip, small crop+rescale, JPEG, blur, brightness/contrast."""
    if strength <= 0:
        return rgb
    h, w = rgb.shape[:2]
    if rng.random() < 0.5:
        rgb = rgb[:, ::-1]
    if rng.random() < 0.5 * strength:                       # random crop (85-100 %) then back to the model size
        s = rng.uniform(0.85, 1.0); ch, cw = int(h * s), int(w * s); y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
        rgb = cv2.resize(np.ascontiguousarray(rgb[y:y + ch, x:x + cw]), (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4 * strength:                       # JPEG compression
        q = rng.randint(int(95 - 50 * strength), 95)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        rgb = cv2.cvtColor(cv2.imdecode(enc, 1), cv2.COLOR_BGR2RGB)
    if rng.random() < 0.25 * strength:                      # controlled blur
        k = rng.choice([3, 5]); rgb = cv2.GaussianBlur(np.ascontiguousarray(rgb), (k, k), 0)
    if rng.random() < 0.5 * strength:                       # brightness / contrast
        a = 1 + rng.uniform(-0.2, 0.2) * strength * 2; b = rng.uniform(-15, 15) * strength
        rgb = np.clip(rgb.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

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

    FaceDataset = ImageDataset                               # backwards-compatible name

    def _seed_worker(worker_id):
        info = torch.utils.data.get_worker_info()
        info.dataset.rng = random.Random(info.dataset.seed + worker_id + 1)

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
except ImportError:  # pragma: no cover
    pass
