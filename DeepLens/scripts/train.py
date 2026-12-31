"""Train ONE run with chosen hyper-parameters (validation metrics only; promotes it as champion).
  python scripts/train.py --name my-run --arch resnet18 --lr 3e-4 --epochs 8"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from deeplens import tuning

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="custom-run"); ap.add_argument("--arch", default=config.DEFAULT_ARCH, choices=config.ARCHS); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd"])
    ap.add_argument("--weight-decay", type=float, default=1e-4); ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    ap.add_argument("--subset", type=int, default=None); ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    c = dict(name=a.name, arch=a.arch, lr=a.lr, batch_size=a.batch_size, optimizer=a.optimizer, weight_decay=a.weight_decay, dropout=a.dropout)
    rep = tuning.run_search([c], dict(epochs=a.epochs, img_size=a.img_size, subset=a.subset, pretrained=not a.no_pretrained))
    print(rep["final_test"])
