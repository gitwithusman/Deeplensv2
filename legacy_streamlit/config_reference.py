"""Central configuration for DeepLens."""
from pathlib import Path
try:
    import torch
except ImportError:  # allows preprocessing/UI tests without torch
    torch = None

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"          # data/raw/REAL/<video_id>/*.jpg  and  data/raw/FAKE/<video_id>/*.jpg
DATA_PROCESSED = ROOT / "data" / "processed"
SPLIT_CSV = DATA_PROCESSED / "splits.csv"
MODELS_DIR = ROOT / "models"
BEST_CKPT = MODELS_DIR / "best_model.pt"
REPORTS_DIR = ROOT / "reports"
ASSETS_DIR = ROOT / "assets"
HISTORY_FILE = ROOT / "data" / "history.jsonl"   # analysis metadata only (never the uploaded media)
MLRUNS_DIR = ROOT / "mlartifacts"           # artifact store
MLFLOW_DB = ROOT / "mlflow.db"               # SQLite tracking store (persistent)
TRACKING_URI = "sqlite:///" + MLFLOW_DB.as_posix()
EXPERIMENT_NAME = "DeepLens-Deepfake-Detection"

APP_NAME = "DeepLens"
APP_TITLE = "DeepLens – AI-Powered Deepfake Image & Video Detection System"
TAGLINE = "See Beyond Reality. Detect What Is Fake."
MODEL_VERSION = "efficientnet_b0-v1"
ACADEMIC_LINE = "Programming for AI Project — 2026"
COPYRIGHT = "© 2027 DeepLens. All Rights Reserved."
CONTACT_EMAIL = "chaudharyusmann07@gmail.com"      # shown on Contact/Privacy/Terms; change or set "" to hide
MLFLOW_UI_URL = "http://localhost:5000"

IMG_SIZE = 224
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
