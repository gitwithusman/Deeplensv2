"""SYNTHETIC smoke-test data (procedural shapes - NOT real photos, NOT AI-generated images). Used only to prove that the code runs.
Refuses to run inside the real project data: set DEEPLENS_HOME to a separate folder (scripts/smoke_test.py does this for you)."""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def synth(rng, fake, size=64):
    img = np.full((size, size, 3), rng.integers(60, 200, 3), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, size // 2 - 6), 0, 0, 360, tuple(int(c) for c in rng.integers(120, 255, 3)), -1)
    cv2.circle(img, (size // 2 - 10, size // 2 - 8), 4, (20, 20, 20), -1); cv2.circle(img, (size // 2 + 10, size // 2 - 8), 4, (20, 20, 20), -1)
    if fake:  # synthetic "artifact": high-frequency noise + blended patch
        img = np.clip(img + rng.normal(0, 22, img.shape), 0, 255).astype(np.uint8)
        x, y = rng.integers(8, size // 2, 2); img[y:y + 16, x:x + 16] = cv2.GaussianBlur(img[y:y + 16, x:x + 16], (7, 7), 0)
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--per-class", type=int, default=120); a = ap.parse_args()
    if config.HOME == config.ROOT:
        sys.exit("Refusing to write synthetic data into the real project folder. Run scripts/smoke_test.py (it uses its own DEEPLENS_HOME).")
    rng = np.random.default_rng(config.SEED)
    for c in config.CLASSES:
        d = config.DATA_RAW / c; d.mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            cv2.imwrite(str(d / f"smoke_{c.lower()}_{i // 3:04d} ({i % 3}).png"), synth(np.random.default_rng(int(rng.integers(0, 10**9))), c == "FAKE"))
    config.SMOKE_MARKER.write_text("SYNTHETIC smoke-test images. Not a research dataset. Results are meaningless.\n")
    print(f"created {2 * a.per_class} synthetic images in {config.DATA_RAW}")
