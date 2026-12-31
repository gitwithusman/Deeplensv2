"""Import an image dataset you downloaded into data/raw/REAL and data/raw/FAKE (copies the files, never modifies the source).
Understands these layouts (case-insensitive):
   <src>/REAL, <src>/FAKE                        <src>/train/REAL|FAKE and <src>/test/REAL|FAKE   (CIFAKE)
  python scripts/import_dataset.py --source "C:\\Users\\me\\Downloads\\cifake" --name CIFAKE
  python scripts/import_dataset.py --source ... --max-per-class 5000        (CPU-friendly subset, seeded)
Writes data/metadata/import_manifest.json with the counts actually copied. Nothing is claimed that is not on disk."""
import argparse, json, random, shutil, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from deeplens import dataset as ds


def find_class_folders(src: Path):
    """Return {class: [folders]} found at depth <= 2."""
    out = {c: [] for c in config.CLASSES}
    for d in [src, *[p for p in src.iterdir() if p.is_dir()]]:
        for c in config.CLASSES:
            f = ds.class_dir(d, c)
            if f.exists() and f.is_dir() and f not in out[c]: out[c].append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True); ap.add_argument("--name", default="custom"); ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    if config.SMOKE_MARKER.exists(): sys.exit("This workspace holds synthetic smoke-test data. Use the real project folder (unset DEEPLENS_HOME).")
    if not a.source.exists(): sys.exit(f"Source folder not found: {a.source}")
    folders = find_class_folders(a.source)
    if not all(folders.values()): sys.exit(f"Could not find both REAL and FAKE folders under {a.source}. Found: { {k: [str(x) for x in v] for k, v in folders.items()} }")
    rng = random.Random(a.seed); counts = {}
    for c in config.CLASSES:
        files = sorted(p for fol in folders[c] for pat in ds.IMG_PATTERNS for p in fol.rglob(pat))
        if a.max_per_class and len(files) > a.max_per_class: files = rng.sample(files, a.max_per_class)
        dest = ds.class_dir(config.DATA_RAW, c) if ds.class_dir(config.DATA_RAW, c).exists() else config.DATA_RAW / c
        dest.mkdir(parents=True, exist_ok=True); n = 0
        for i, f in enumerate(files):
            target = dest / f"{a.name.lower()}_{f.parent.name.lower()}_{f.name}".replace(" ", "")
            if not target.exists(): shutil.copy2(f, target)
            n += 1
            if n % 5000 == 0: print(f"  {c}: {n}/{len(files)}")
        counts[c] = n; print(f"{c}: copied {n} files from {len(folders[c])} folder(s)")
    config.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    mf = config.METADATA_DIR / "import_manifest.json"; prev = json.loads(mf.read_text()) if mf.exists() else {"imports": []}
    prev["imports"].append({"dataset": a.name, "source_folder_name": a.source.name, "copied": counts, "max_per_class": a.max_per_class, "seed": a.seed, "at": datetime.now().isoformat(timespec="seconds")})
    mf.write_text(json.dumps(prev, indent=2)); print("\nNext: python scripts/prepare_dataset.py")


if __name__ == "__main__":
    main()
