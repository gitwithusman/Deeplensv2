"""Central configuration for DeepLens (single source of truth for paths and constants)."""
import os
from pathlib import Path
try:
    import torch
except ImportError:  # allows preprocessing/web tests without torch
    torch = None

ROOT = Path(__file__).resolve().parent
# DEEPLENS_HOME relocates ALL mutable state (data, models, reports, MLflow store, logs). The smoke-test workflow uses it so that
# synthetic data can never mix with a real dataset or overwrite a real model. Default: the project folder.
HOME = Path(os.environ.get("DEEPLENS_HOME", str(ROOT))).resolve()
DATA_DIR = HOME / "data"
DATA_RAW = DATA_DIR / "raw"                  # data/raw/REAL/*.jpg  and  data/raw/FAKE/*.jpg  (sub-folders allowed = source groups)
DATA_PROCESSED = DATA_DIR / "processed"      # manifest.csv, rejected.csv, dataset_stats.json
DATASETS_DIR = DATA_DIR / "datasets"                 # downloaded archive + organised copy (see deeplens/acquire.py)
DATASET_ZIP = DATASETS_DIR / "real_fake_dataset.zip"
EXTRACTED_DIR = DATASETS_DIR / "extracted"           # extracted/{train,validation,test}/{REAL,FAKE}
SPLIT_CSV = DATA_DIR / "splits.csv"
METADATA_DIR = DATA_DIR / "metadata"
MODELS_DIR = HOME / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
BEST_CKPT = MODELS_DIR / "best_model.pt"
REPORTS_DIR = HOME / "reports"
GENERATED_DIR = REPORTS_DIR / "generated"      # downloadable reports created by the website (metadata + a <=320 px preview for the PDF)
EVALUATION_DIR = REPORTS_DIR / "evaluation"
TUNING_DIR = REPORTS_DIR / "tuning"
HISTORY_FILE = DATA_DIR / "history.jsonl"      # analysis metadata only (never the uploaded media)
LOG_DIR = HOME / "logs"
MLRUNS_DIR = HOME / "mlartifacts"            # MLflow artifact store
MLFLOW_DB = HOME / "mlflow.db"               # MLflow SQLite tracking store
TRACKING_URI = "sqlite:///" + MLFLOW_DB.as_posix()
ASSETS_DIR = ROOT / "assets"
FRONTEND_DIR = ROOT / "frontend"
SMOKE_MARKER = DATA_RAW / "SMOKE_TEST_ONLY.txt"   # present only in synthetic smoke-test workspaces

EXPERIMENT_NAME = "DeepLens-AI-Image-Detection"
EXPERIMENT_DESCRIPTION = "Hyper-parameter experiments for REAL vs FAKE (AI-generated) image classification with PyTorch CNNs."
REGISTERED_MODEL = "DeepLens-Detector"
CHAMPION_ALIAS = "champion"

APP_NAME = "DeepLens"
APP_TITLE = "DeepLens — AI Image Detection Platform"
TAGLINE = "See Beyond Reality. Detect What Is Fake."
MODEL_VERSION = "deeplens-v4"
ACADEMIC_LINE = "Programming for AI Project — 2026"
COPYRIGHT = "© 2027 DeepLens. All Rights Reserved."
CONTACT_EMAIL = "chaudharyusmann07@gmail.com"      # shown on Contact/Privacy/Terms; change or set "" to hide
MLFLOW_UI_URL = "http://localhost:5000"

IMG_SIZE = 224                       # default input size (tunable per run; stored with every model)
MIN_IMAGE_SIDE = 16                  # smaller images are rejected during dataset preparation
ARCHS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")
DEFAULT_ARCH = "resnet18"            # good accuracy / size / CPU-speed balance; compared against the others in tuning
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = ["REAL", "FAKE"]          # index 0 = REAL, index 1 = FAKE
SEED = 42

# Upload limits
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTS = {".mp4", ".avi", ".mov"}
MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 100
MAX_VIDEO_SECONDS = 120
MAX_FRAMES = 60

DEVICE = (torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch else "cpu")

MAX_CONCURRENT_INFERENCE = int(os.environ.get("DEEPLENS_MAX_INFERENCE", "2"))     # simultaneous forward passes (bounds memory and latency)
RATE_LIMIT_PER_MIN = int(os.environ.get("DEEPLENS_RATE_LIMIT", "60"))             # analysis requests per client per minute (0 = off)
DOMAIN_MAX_SIDE = os.environ.get("DEEPLENS_DOMAIN_MAX_SIDE")                              # override the model's validated max image side (0 = never flag large images; at your own risk)
