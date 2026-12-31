"""Inspects the real dataset on disk. Every number comes from scanning files - nothing is assumed or invented."""
from __future__ import annotations
import hashlib, json, time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import config as core
from deeplens import dataset as ds

_cache: dict = {"t": 0, "deep": False, "val": None}
KNOWN_DATASETS = [
    {"name": "CIFAKE - Real and AI-Generated Synthetic Images", "source": "Bird & Lotfi, 'CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images' (IEEE Access, 2024)",
     "url": "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images", "published_counts": "100,000 train + 20,000 test, balanced REAL/FAKE (as published by the authors)",
     "format": "32x32 images; REAL from CIFAR-10, FAKE generated with Stable Diffusion v1.4", "licence": "Check the licence shown on the Kaggle dataset page before use", "limits": "Tiny images; one generator; not representative of modern generators or large photos",
     "access": "Kaggle account + API token (python scripts/download_dataset.py) or manual download + scripts/import_dataset.py"}]


def _check(name: str, status: str, detail: str) -> dict:
    return {"name": name, "status": status, "detail": detail}      # status: ok | warn | fail


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(core.HOME).as_posix()
    except ValueError:
        return Path(p).name


def _scan_raw() -> dict:
    """Image counts per class. Uses data/datasets/extracted (train+validation+test) when that is where the data lives, else data/raw."""
    out = {}
    from deeplens import acquire
    raw_has = any(any(True for pat in ds.IMG_PATTERNS for _ in ds.class_dir(core.DATA_RAW, c).rglob(pat)) for c in core.CLASSES if ds.class_dir(core.DATA_RAW, c).exists())
    if not raw_has and acquire.extracted_ready():
        cnt = acquire.count_extracted(core.EXTRACTED_DIR)
        for cname in core.CLASSES:
            out[cname] = {"dir": f"data/datasets/extracted/*/{cname}", "exists": True, "empty_dirs": 0, "images": sum(cnt[sp][cname] for sp in cnt)}
        return out
    for cname in core.CLASSES:
        d = ds.class_dir(core.DATA_RAW, cname)
        info = {"dir": f"data/raw/{d.name}", "exists": d.exists(), "images": 0, "empty_dirs": 0}
        if d.exists():
            info["images"] = sum(1 for pat in ds.IMG_PATTERNS for _ in d.rglob(pat))
            info["empty_dirs"] = sum(1 for p in d.rglob("*") if p.is_dir() and not any(p.iterdir()))
        out[cname] = info
    return out


def _stats() -> dict | None:
    f = core.DATA_PROCESSED / "dataset_stats.json"
    return json.loads(f.read_text()) if f.exists() else None


def _deep(df, limit: int = 20000) -> dict:
    """Re-open files, check dimensions, find duplicates, test preprocessing and Dataset/DataLoader loading."""
    from deeplens import preprocessing as pp
    paths = []
    for c in core.CLASSES:
        d = ds.class_dir(core.DATA_RAW, c)
        if d.exists():
            for pat in ds.IMG_PATTERNS: paths += list(d.rglob(pat))
    corrupted, small, seen, dups, n = [], 0, {}, [], 0
    for p in paths[:limit]:
        n += 1
        im = cv2.imread(str(p))
        if im is None or im.size == 0:
            corrupted.append(_rel(p)); continue
        if min(im.shape[:2]) < core.MIN_IMAGE_SIDE: small += 1
        hsh = hashlib.sha1(p.read_bytes()).hexdigest()
        if hsh in seen: dups.append([seen[hsh], _rel(p)])
        else: seen[hsh] = _rel(p)
    pre_ok = loader_ok = None; loader_msg = None
    if paths:
        try:
            im = cv2.imread(str(paths[0])); pre_ok = pp.normalize_rgb(pp.prepare_whole(im, 64)).shape == (3, 64, 64)
        except Exception: pre_ok = False
    if df is not None and len(df):
        try:
            loaders = ds.make_loaders(df, batch_size=min(4, len(df[df.split == "train"])), img_size=64); xb, yb = next(iter(loaders["train"]))
            loader_ok = tuple(xb.shape[1:]) == (3, 64, 64)
        except Exception as e:
            loader_ok, loader_msg = False, f"{type(e).__name__}: {str(e)[:100]}"
    return {"checked": n, "truncated": len(paths) > limit, "corrupted": corrupted[:50], "corrupted_count": len(corrupted), "duplicates": dups[:50], "duplicate_count": len(dups),
            "small_images": small, "preprocessing_ok": pre_ok, "dataloader_ok": loader_ok, "dataloader_message": loader_msg}


def inspect(deep: bool = False, use_cache: bool = True) -> dict:
    if use_cache and _cache["val"] is not None and time.time() - _cache["t"] < 30 and (_cache["deep"] or not deep):
        return _cache["val"]
    raw = _scan_raw(); stats = _stats(); checks = []; smoke = core.SMOKE_MARKER.exists()
    df = None
    if core.SPLIT_CSV.exists():
        try: df = ds.load_splits()
        except Exception: df = None
    for c, i in raw.items():
        if not i["exists"]:
            checks.append(_check(f"{c} folder", "fail", f"{i['dir']} is missing. Run python scripts/download_dataset.py or put {'authentic' if c == 'REAL' else 'AI-generated'} images there (python scripts/import_dataset.py --source <folder>)."))
        elif i["images"] == 0:
            checks.append(_check(f"{c} images", "fail", f"{i['dir']} exists but contains no images - an empty folder is not a dataset."))
        else:
            checks.append(_check(f"{c} images", "ok", f"{i['images']} image files"))
    if df is None:
        checks.append(_check("splits.csv", "fail", "data/splits.csv missing - run: python scripts/prepare_dataset.py"))
    else:
        try: ds.assert_no_leakage(df); leak = False
        except AssertionError: leak = True
        checks.append(_check("splits.csv", "ok", f"{len(df)} rows (train/val/test)"))
        checks.append(_check("Leakage between splits", "fail" if leak else "ok", "A source group or duplicate image spans several splits!" if leak else "Every source group is in exactly one split"))
        missing = int((~df["path"].map(lambda p: ds.resolve(p).exists())).sum()) if len(df) <= 50000 else None
        if missing: checks.append(_check("Split file paths", "fail", f"{missing} file(s) listed in splits.csv do not exist - re-run prepare_dataset.py"))
        elif missing == 0: checks.append(_check("Split file paths", "ok", "All files listed in splits.csv exist"))
        if any(((df.split == s).sum() == 0) for s in ("train", "val", "test")): checks.append(_check("Split sizes", "fail", "At least one split is empty"))
    if stats is None: checks.append(_check("Dataset statistics", "warn", "data/processed/dataset_stats.json missing - run prepare_dataset.py"))
    else:
        rj = stats["rejected"]["total"]; checks.append(_check("Validation", "warn" if rj else "ok", f"{rj} image(s) rejected (corrupted / too small / duplicate / label conflict)" if rj else "No corrupted, duplicate or conflicting images"))
    if (core.DATA_DIR / "README.md").exists(): checks.append(_check("data/README.md", "ok", "present"))
    else: checks.append(_check("data/README.md", "warn", "missing"))
    if smoke: checks.append(_check("Data kind", "warn", "SYNTHETIC smoke-test data - proves the pipeline only; not a research dataset"))
    deep_res = _deep(df) if deep else None
    if deep_res:
        checks.append(_check("File readability", "fail" if deep_res["corrupted_count"] else "ok", f"{deep_res['corrupted_count']} unreadable of {deep_res['checked']} checked"))
        checks.append(_check("Duplicate files", "warn" if deep_res["duplicate_count"] else "ok", f"{deep_res['duplicate_count']} duplicate image(s) still present in data/raw"))
        checks.append(_check("Preprocessing", "ok" if deep_res["preprocessing_ok"] else ("fail" if deep_res["preprocessing_ok"] is False else "warn"), "resize -> normalise -> tensor [3,S,S]" if deep_res["preprocessing_ok"] else "could not test"))
        checks.append(_check("Dataset + DataLoader", "ok" if deep_res["dataloader_ok"] else ("fail" if deep_res["dataloader_ok"] is False else "warn"), deep_res["dataloader_message"] or "DataLoader yields [B,3,S,S] batches"))
    imports = []
    mf = core.METADATA_DIR / "import_manifest.json"
    if mf.exists(): imports = json.loads(mf.read_text()).get("imports", [])
    populated = raw["REAL"]["images"] > 0 and raw["FAKE"]["images"] > 0
    state = "smoke_test" if (smoke and populated and not any(c["status"] == "fail" for c in checks)) else ("ready" if all(c["status"] == "ok" for c in checks) else ("missing" if any(c["status"] == "fail" for c in checks) else "partial"))
    out = {"state": state, "populated": populated, "data_kind": "smoke_test" if smoke else ("real" if populated else "none"), "generated": datetime.now().isoformat(timespec="seconds"),
           "image_size_hint": core.IMG_SIZE, "classes": core.CLASSES, "raw": raw, "totals": {"real": raw["REAL"]["images"], "fake": raw["FAKE"]["images"], "files": raw["REAL"]["images"] + raw["FAKE"]["images"]},
           "stats": stats, "splits": stats["per_split"] if stats else None, "deep": deep_res, "checks": checks, "imports": imports, "known_datasets": KNOWN_DATASETS,
           "how_to_prepare": ["python -m pip install kaggle        # and put kaggle.json in %USERPROFILE%\\.kaggle", "python scripts/download_dataset.py --max-per-class 5000", "# or: python scripts/import_dataset.py --source \"C:\\path\\to\\cifake\" --name CIFAKE",
                              "python scripts/prepare_dataset.py", "python scripts/verify_environment.py --deep"]}
    _cache.update(t=time.time(), deep=deep, val=out)
    return out


def write_metadata(info: dict | None = None) -> list[str]:
    info = info or inspect(deep=True, use_cache=False)
    core.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    (core.METADATA_DIR / "dataset_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return ["data/metadata/dataset_info.json"]
