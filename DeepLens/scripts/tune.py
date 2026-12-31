"""Hyper-parameter experiments with MLflow tracking.
  python scripts/tune.py --trials 8 --epochs 6 --img-size 96 --subset 3000      (CPU-friendly random search, seed 42)
  python scripts/tune.py --preset                                                   (3 hand-picked baseline configurations)
Every trial = one MLflow run. The best run by VALIDATION F1 is promoted (registry alias 'champion' + models/best_model.pt);
only then is the test split evaluated, once. Output: reports/tuning/tuning_report.{json,md}."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from deeplens import tuning


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=8); ap.add_argument("--preset", action="store_true"); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--img-size", type=int, default=config.IMG_SIZE); ap.add_argument("--subset", type=int, default=None, help="max TRAIN images per class (CPU speed)")
    ap.add_argument("--patience", type=int, default=3); ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--archs", nargs="+", default=None, help="restrict architectures, e.g. --archs mobilenet_v3_small resnet18")
    a = ap.parse_args()
    space = dict(tuning.SPACE); 
    if a.archs: space["arch"] = a.archs
    cfgs = tuning.PRESETS if a.preset else tuning.sample_configs(a.trials, a.seed, space)
    common = dict(epochs=a.epochs, img_size=a.img_size, subset=a.subset, patience=a.patience, pretrained=not a.no_pretrained, seed=a.seed)
    rep = tuning.run_search(cfgs, common)
    print("\n" + (config.TUNING_DIR / "tuning_report.md").read_text())


if __name__ == "__main__":
    main()
