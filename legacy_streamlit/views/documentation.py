import streamlit as st
import config
from deeplens import ui, content

ui.page_hero("DOCUMENTATION", "Technical Documentation", "Everything needed to install, train, evaluate and run DeepLens. Matches the source code in this repository.")
tabs = st.tabs(["Overview", "Folder structure", "Install", "Dataset", "Model & training", "MLflow & evaluation", "Inference & Grad-CAM", "Run", "Troubleshooting"])

with tabs[0]:
    st.markdown("**DeepLens** is a Streamlit application backed by a PyTorch EfficientNet-B0 deepfake classifier. Training and inference are separate: the app never trains; it loads `models/best_model.pt`.")
    pipe = "<i>→</i>".join(f'<span class="{"hl" if i in (5, 6) else ""}">{p}</span>' for i, p in enumerate(content.PIPELINE))
    st.markdown(f'<div class="dl-pipe">{pipe}</div>', unsafe_allow_html=True)
    st.markdown("**API documentation:** DeepLens exposes no HTTP API; the Python modules below are the programmatic interface.")
    st.table({"Module": ["config.py", "deeplens/preprocessing.py", "deeplens/dataset.py", "deeplens/model.py", "deeplens/train.py", "deeplens/evaluate.py", "deeplens/gradcam.py",
                         "deeplens/inference.py", "deeplens/video.py", "deeplens/validation.py", "deeplens/tracking.py", "deeplens/reports.py", "deeplens/history.py", "deeplens/ui.py"],
              "Responsibility": ["Paths, constants, limits, class mapping, device", "Face detection (Haar), crop, resize 224, normalise, tensor", "Index data, video-grouped split, leakage assert, augmentation, Dataset",
                                 "EfficientNet-B0 builder, checkpoint save/load", "Training loop, MLflow logging, best-model promotion", "Metrics (scikit-learn) and plots (Matplotlib)",
                                 "Grad-CAM on the last conv block", "Detector: load checkpoint, softmax probabilities, Grad-CAM", "Seek-based frame sampling, metadata, aggregation",
                                 "Upload validation", "Read MLflow runs/artifacts and saved evaluation reports", "JSON / TXT reports", "Persisted analysis metadata", "Design system and components"]})

with tabs[1]:
    st.code("""DeepLens/
  app.py  config.py  requirements.txt  README.md
  assets/      logo.svg  style.css  fx.js  hero3d.html  haarcascade_frontalface_default.xml
  deeplens/    preprocessing dataset model train evaluate gradcam inference video validation
               tracking reports history state info content ui
  views/       home about features how_it_works image_scanner video_scanner dashboard
               performance mlflow_page documentation contact privacy terms faq
  scripts/     prepare_dataset.py  make_dev_sample.py  run_experiments.py
  tests/       test_pipeline.py  test_app.py
  data/raw/{REAL,FAKE}/<video_id>/*.jpg   data/processed/splits.csv   data/history.jsonl
  models/best_model.pt  best_info.json     reports/<run_id>/...     mlflow.db  mlartifacts/""")

with tabs[2]:
    st.code("""cd DeepLens
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1            # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt        # CPU PyTorch from PyPI
# NVIDIA GPU: install the CUDA build of torch/torchvision first (command from https://pytorch.org/get-started/locally/), then the line above""", language="powershell")
    st.markdown("`opencv-python` is pinned `<5` because OpenCV 5 wheels may not ship the Haar cascade; a copy is vendored in `assets/` as a fallback anyway.")

with tabs[3]:
    st.markdown("""**Datasets (licences apply — you must request/accept them):** FaceForensics++ (github.com/ondyari/FaceForensics) and DFDC (ai.meta.com/datasets/dfdc). Do not redistribute them.

Arrange videos as `videos/REAL/*.mp4` and `videos/FAKE/*.mp4`, then extract face crops (one folder per source video) and build the split:""")
    st.code("python scripts/prepare_dataset.py --extract-videos videos --every 10 --max-per-video 20 --regime full", language="powershell")
    st.markdown("The split is **grouped by source video** (stratified per class, ~70/15/15) and `assert_no_leakage` fails if a video appears in two splits. Augmentation (training only): horizontal flip, JPEG compression, Gaussian blur, brightness/contrast.\n\n**Development sample (pipeline test only — synthetic, not faces):**")
    st.code("python scripts/make_dev_sample.py\npython scripts/prepare_dataset.py --regime dev_sample", language="powershell")

with tabs[4]:
    st.markdown("""- **Architecture:** `torchvision.models.efficientnet_b0` (ImageNet weights) → classifier `Dropout(p) + Linear(1280, 2)`; class 0 = REAL, 1 = FAKE.
- **Loss / optimiser:** `CrossEntropyLoss(label_smoothing)` / `Adam(lr, weight_decay)`. Configurable: learning rate, batch size, epochs, dropout, label smoothing, augmentation strength.
- **Selection:** each epoch evaluates validation F1; the best epoch's weights are restored. Across runs, the best (validation F1, then lower validation loss) is copied to `models/best_model.pt`.
- **Device:** CUDA if available, otherwise CPU.""")
    st.code("python scripts/run_experiments.py --epochs 5\n# offline smoke test (no ImageNet download):\npython scripts/run_experiments.py --epochs 1 --no-pretrained", language="powershell")
    st.table({"Run": ["exp1-baseline", "exp2-low-lr-smooth", "exp3-strong-aug"], "lr": ["1e-4", "3e-5", "1e-4"], "batch": [32, 32, 16], "dropout": [0.3, 0.4, 0.5],
              "label smoothing": [0.0, 0.1, 0.05], "augmentation": [0.3, 0.5, 0.8]})

with tabs[5]:
    st.markdown("""Experiment **DeepLens-Deepfake-Detection** (SQLite `mlflow.db`, artifacts `mlartifacts/`). Each run logs parameters, per-epoch `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`, `val_precision/recall/f1/roc_auc/log_loss`, final `test_*` metrics, `training_duration_s`, plots, classification report, Grad-CAM samples, checkpoint and model.
Test metrics are computed with scikit-learn on the held-out split and saved to `reports/<run_id>/evaluation.json`, which the Performance page reads.""")
    st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000", language="powershell")

with tabs[6]:
    st.markdown(f"""**Image:** validate → decode → Haar face detection (largest face, 25 % margin) → resize 224 × 224 → ImageNet mean/std normalisation → tensor → EfficientNet-B0 → softmax → label FAKE if P(FAKE) ≥ 0.5. No face ⇒ error, no prediction.

**Video:** metadata via OpenCV → seek to every N s (≤ {config.MAX_FRAMES} frames, ≤ {config.MAX_VIDEO_SECONDS} s, ≤ {config.MAX_VIDEO_MB} MB) → per-frame face detection + scoring → **mean FAKE probability** = video score. Frames with no face are skipped; with several faces the largest is used; if no frame has a face, no prediction is made.

**Grad-CAM:** forward hook on `model.features[-1]`; channel weights = mean gradient of the predicted-class logit; ReLU of weighted sum; resized to 224 and overlaid.""")
    ui.note(content.GRADCAM_NOTE)

with tabs[7]:
    st.code("streamlit run app.py\n# in a second terminal (optional):\nmlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000\n# tests:\npytest -q", language="powershell")

with tabs[8]:
    st.markdown("""| Symptom | Cause / fix |
|---|---|
| “Model not ready” | No `models/best_model.pt`. Run `python scripts/run_experiments.py`. |
| “No face detected” | Use a clear, frontal, larger face; Haar cannot see profiles or heavy occlusion. |
| `Face-detector file not found` | Restore `assets/haarcascade_frontalface_default.xml`; keep `opencv-python<5`. |
| `No images found under data/raw` | Run `prepare_dataset.py --extract-videos …` or `make_dev_sample.py` first. |
| `Class … has only N source videos` | The grouped split needs ≥ 3 source videos per class. |
| Downloading ImageNet weights fails | Use `--no-pretrained` for a smoke test, or connect to the internet once. |
| Scripts blocked in PowerShell | `Set-ExecutionPolicy -Scope Process Bypass` |
| MLflow page empty | Train first, run from the project folder so `mlflow.db` is found. |
| 3D lens not visible | WebGL or the CDN is blocked; a static lens is shown instead — the app still works. |""")
