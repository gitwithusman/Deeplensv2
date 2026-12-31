"""Validate + prepare the dataset in data/raw  ->  data/splits.csv, data/processed/{manifest,rejected,dataset_stats}.
  python scripts/prepare_dataset.py                 (seed 42, 70/15/15 split)
  python scripts/prepare_dataset.py --seed 7 --val 0.1 --test 0.2
Steps: scan -> decode every image (reject corrupted / tiny) -> drop exact duplicates & label conflicts -> group-aware split
(images sharing a source group never cross splits) -> write splits.csv + statistics. Resizing/normalisation/augmentation happen
in the Dataset transform (deeplens/dataset.py), so no second copy of the images is stored."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from deeplens import dataset as ds


def extract_videos(video_root: Path, every: int, per_video: int):
    """Optional: turn REAL/FAKE videos into face-crop frames (legacy deepfake workflow)."""
    import cv2
    from deeplens import preprocessing as pp
    for cname in config.CLASSES:
        vdir = ds.class_dir(video_root, cname)
        vids = sorted(p for pat in ("*.mp4", "*.avi", "*.mov") for p in vdir.glob(pat))
        if not vids: print(f"WARNING: no videos found in {vdir}")
        for vp in vids:
            out = ds.class_dir(config.DATA_RAW, cname) / vp.stem; out.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(str(vp)); n = k = 0
            while k < per_video:
                ok, fr = cap.read()
                if not ok: break
                if n % every == 0:
                    face, _ = pp.detect_face(fr)
                    if face is not None: cv2.imwrite(str(out / f"{k:04d}.jpg"), pp.resize_to(face)); k += 1
                n += 1
            cap.release(); print(f"{cname}/{vp.stem}: {k} face frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=config.SEED); ap.add_argument("--val", type=float, default=0.15); ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--extract-videos", type=Path, default=None)
    ap.add_argument("--source", choices=["auto", "raw", "extracted"], default="auto",
                    help="extracted = data/datasets/extracted (made by download_dataset.py, keeps its train/validation/test split); raw = data/raw; auto = extracted if present")
    a = ap.parse_args()
    if a.extract_videos: extract_videos(a.extract_videos, 10, 20)
    try:
        from deeplens import acquire
        use_extracted = a.source == "extracted" or (a.source == "auto" and acquire.extracted_ready())
        stats = ds.prepare_extracted(a.seed) if use_extracted else ds.prepare(a.val, a.test, a.seed)
        print("source:", "data/datasets/extracted" if use_extracted else "data/raw")
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"\nNOT PREPARED: {e}")
    print(json.dumps({k: stats[k] for k in ("data_kind", "total_images", "real", "fake", "per_split", "rejected")}, indent=2))
    print(f"\nwrote {ds.rel(config.SPLIT_CSV)}, data/processed/manifest.csv, rejected.csv, dataset_stats.json  | leakage check passed")
    if stats["data_kind"] == "smoke_test": print("NOTE: this is SYNTHETIC smoke-test data - results say nothing about real performance.")


if __name__ == "__main__":
    main()
