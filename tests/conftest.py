"""Shared fixtures. `trained` builds an ISOLATED workspace (temp folder) with SYNTHETIC smoke-test data, runs a real 3-trial
hyper-parameter search with MLflow, and tears everything down. Synthetic data never touches data/ or models/ of the project."""
import shutil, sys
from pathlib import Path
import cv2, numpy as np, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import config

PATH_KEYS = {"DATA_DIR": "data", "DATA_RAW": "data/raw", "DATA_PROCESSED": "data/processed", "SPLIT_CSV": "data/splits.csv", "DATASETS_DIR": "data/datasets", "DATASET_ZIP": "data/datasets/real_fake_dataset.zip", "EXTRACTED_DIR": "data/datasets/extracted", "METADATA_DIR": "data/metadata", "MODELS_DIR": "models",
             "CHECKPOINT_DIR": "models/checkpoints", "BEST_CKPT": "models/best_model.pt", "REPORTS_DIR": "reports", "GENERATED_DIR": "reports/generated", "EVALUATION_DIR": "reports/evaluation",
             "TUNING_DIR": "reports/tuning", "HISTORY_FILE": "data/history.jsonl", "LOG_DIR": "logs", "MLRUNS_DIR": "mlartifacts", "MLFLOW_DB": "mlflow.db", "SMOKE_MARKER": "data/raw/SMOKE_TEST_ONLY.txt"}


def redirect(mp, home: Path):
    mp.setattr(config, "HOME", home)
    for k, v in PATH_KEYS.items():
        mp.setattr(config, k, home / v)
    mp.setattr(config, "TRACKING_URI", "sqlite:///" + (home / "mlflow.db").as_posix())


def write_smoke_images(per_class=60, seed=0):
    import make_smoke_data as mk
    rng = np.random.default_rng(seed)
    for c in config.CLASSES:
        d = config.DATA_RAW / c; d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            cv2.imwrite(str(d / f"smoke_{c.lower()}_{i // 3:03d} ({i % 3}).png"), mk.synth(np.random.default_rng(int(rng.integers(0, 10**9))), c == "FAKE"))
    config.SMOKE_MARKER.write_text("synthetic")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Empty isolated workspace (no data, no model)."""
    redirect(monkeypatch, tmp_path); return tmp_path


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("deeplens_ws"); mp = pytest.MonkeyPatch(); redirect(mp, tmp)
    write_smoke_images(60)
    from deeplens import dataset as ds, tuning
    stats = ds.prepare()
    cfgs = [dict(name="t-mobile-adam", arch="mobilenet_v3_small", lr=1e-3, batch_size=16, optimizer="adam", weight_decay=0.0, dropout=0.2),
            dict(name="t-resnet-adamw", arch="resnet18", lr=3e-4, batch_size=16, optimizer="adamw", weight_decay=1e-4, dropout=0.3),
            dict(name="t-mobile-sgd", arch="mobilenet_v3_small", lr=1e-2, batch_size=32, optimizer="sgd", weight_decay=1e-2, dropout=0.5)]
    report = tuning.run_search(cfgs, dict(epochs=2, img_size=48, pretrained=False, patience=2))
    from backend.services import model_service
    model_service.reset()
    yield {"home": tmp, "stats": stats, "report": report, "cfgs": cfgs}
    mp.undo(); shutil.rmtree(tmp, ignore_errors=True)
