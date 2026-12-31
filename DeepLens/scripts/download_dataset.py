"""Download, verify, extract and organise a REAL vs FAKE image dataset (CIFAKE by default).

  python scripts/download_dataset.py                          tries: --url / DEEPLENS_DATASET_URL, Kaggle, Hugging Face (in that order)
  python scripts/download_dataset.py --source kaggle          Kaggle only (needs %USERPROFILE%\\.kaggle\\kaggle.json)
  python scripts/download_dataset.py --url https://host/x.zip public ZIP with REAL/ and FAKE/ folders
  python scripts/download_dataset.py --zip C:\\Users\\me\\Downloads\\archive.zip     a ZIP you already downloaded
  python scripts/download_dataset.py --max-per-class 10000    CPU-friendly subset (seeded)
  python scripts/download_dataset.py --force                  re-download and rebuild

Result: data/datasets/real_fake_dataset.zip and data/datasets/extracted/{train,validation,test}/{REAL,FAKE}.
Interrupted downloads resume; a valid archive or an already organised folder is never downloaded twice.
Then run:  python scripts/prepare_dataset.py   (validates, removes corrupted/duplicate files, writes data/splits.csv).
Dataset: CIFAKE (Bird & Lotfi, IEEE Access 2024). Read the licence on its Kaggle page before use. Nothing is ever simulated."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from deeplens import acquire


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["auto", "url", "kaggle", "huggingface"], default="auto")
    ap.add_argument("--url"); ap.add_argument("--sha256", help="expected SHA-256 of the ZIP (optional, verified after download)")
    ap.add_argument("--zip", type=Path, help="use a ZIP you downloaded yourself")
    ap.add_argument("--max-per-class", type=int, default=None); ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    try:
        rep = acquire.acquire(a.source, a.url, a.sha256, a.max_per_class, a.force, a.seed, local_zip=a.zip)
    except acquire.AcquireError as e:
        sys.exit(f"\nDATASET NOT AVAILABLE (nothing was created or simulated):\n{e}")
    print("\nImages per split:"); print(json.dumps(rep["counts"], indent=2))
    print("\nNext: python scripts/prepare_dataset.py")


if __name__ == "__main__":
    main()
