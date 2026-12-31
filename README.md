# DeepLens — AI Real vs Fake Image Detection

DeepLens is a PyTorch-based image-classification project that estimates whether an image is **REAL** or **FAKE (AI-generated)**. It includes a Flask web application, image preprocessing, EfficientNet/MobileNet/ResNet model support, training and evaluation scripts, Grad-CAM explanations, PDF reports, and MLflow experiment tracking.

> **Important scope limitation:** the included selected model was trained and evaluated on CIFAKE-style 32×32 source images using a 64×64 model input. It is not a universal AI-image detector and should not be treated as proof of authenticity. The app's configured domain checks are intended to avoid making unsupported claims on out-of-domain inputs.

## What is included in this ZIP

- Selected checkpoint: `models/best_model.pt` (EfficientNet-B0, 64×64 input).
- Checkpoint metadata: `models/model_config.json` and `models/best_info.json`.
- MLflow SQLite tracking database: `mlflow.db`.
- MLflow run/model artifacts: `mlartifacts/`.
- Recorded run reports and plots: `reports/`.
- Dataset manifests: `data/splits.csv` and `data/processed/manifest.csv`.
- Training, tuning, evaluation and verification scripts under `scripts/`.
- Model code under `deeplens/`, API/backend under `backend/`, and web UI under `frontend/`.

**Dataset availability:** the ZIP does **not** include `data/datasets/real_fake_dataset.zip` or the extracted image folders. The manifest files describe the prior prepared dataset but do not contain the image bytes. You can use the included checkpoint for inference immediately after installing dependencies; to reproduce training, first obtain the dataset and prepare it as described below.

## Environment

- Python 3.10 or newer (Python 3.11 is the recommended tested target).
- CPU is supported; a compatible CUDA-enabled PyTorch installation can accelerate training.
- Windows PowerShell commands below quote paths containing spaces.
- Install PyTorch/torchvision using the command appropriate for your CPU/CUDA setup from the official PyTorch installer selector, then install the remaining requirements.

## Quick start — Windows PowerShell

```powershell
cd "C:\path\to\DeepLens"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install torch and torchvision for your machine using the official PyTorch instructions.
python -m pip install -r requirements.txt
python scripts/verify_environment.py
python run.py
```

Open `http://127.0.0.1:8000`.

If PowerShell blocks script activation, use:
```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## Use the included trained model

The selected checkpoint is `models/best_model.pt`. The model metadata records:

- Architecture: `efficientnet_b0`
- Input: RGB image tensor `[B, 3, 64, 64]`
- Output: two logits `[B, 2]`
- Class mapping: `REAL = 0`, `FAKE = 1`
- Selected MLflow run: `9ce12f43841e488da939dee77e80e2e9`

The web application loads this checkpoint for image inference. A missing or incompatible checkpoint should be treated as a model-readiness error, not as a reason to invent a prediction.

## Reproduce the dataset and training pipeline

The dataset archive is not bundled. Obtain the CIFAKE archive from the source referenced in `docs/EVALUATION.md`, or provide a compatible local archive. The download script supports configured URLs, Kaggle credentials and supported public mirrors; a Kaggle token may be required depending on the source.

```powershell
# Option A: download using the script's supported source discovery
python scripts/download_dataset.py --max-per-class 10000

# Option B: import a ZIP you already obtained
python scripts/download_dataset.py --zip "C:\path\to\real_fake_dataset.zip"

# Validate, deduplicate and prepare train/validation/test manifests
python scripts/prepare_dataset.py
python scripts/verify_environment.py --deep

# Run reproducible hyperparameter experiments (test data is reserved for final evaluation)
python scripts/tune.py --trials 8 --epochs 6 --img-size 64 --subset 3000

# Or run one explicit training experiment
python scripts/train.py --name my-run --arch efficientnet_b0 --lr 0.0005 --epochs 6 --img-size 64

# Evaluate the selected checkpoint on the held-out test split
python scripts/evaluate.py
```

Use `--no-pretrained` if pretrained weights cannot be downloaded. Do not claim that the training has been reproduced until the dataset preparation, training and evaluation commands complete successfully in your environment.

## MLflow

The included `mlflow.db` records the `DeepLens-AI-Image-Detection` experiment. The included database has eight FINISHED runs and two KILLED runs. The registered model `DeepLens-Detector` has READY version 2 and the `champion` alias pointing to version 2.

Start the UI from the project root:
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```
Open `http://127.0.0.1:5000`.

Load the registered model in Python:
```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/DeepLens-Detector@champion")
```

Or load a specific run model:
```python
model = mlflow.pytorch.load_model("runs:/9ce12f43841e488da939dee77e80e2e9/model")
```

The current audit environment did not have the `mlflow` Python package installed, so the SQLite records and artifact layout were inspected directly, but the MLflow Python loader/UI were not launched during this audit. Install `requirements.txt` before demonstrating those operations.

## Tensor-shape trace

For the selected EfficientNet-B0 at the trained 64×64 resolution, a batch of eight images follows this shape path:

```text
Input RGB batch       [8, 3, 64, 64]
EfficientNet features [8, 1280, 2, 2]
Adaptive average pool [8, 1280, 1, 1]
Flatten               [8, 1280]
Dropout + Linear      [8, 2]       # REAL and FAKE logits
Softmax               [8, 2]       # probabilities sum to 1
```

The general architecture shape checker can be run with:
```powershell
python scripts/verify_shapes.py
```

## Tests and verification

```powershell
python -m compileall -q .
python -m pytest -q
```

The audit build environment used for this ZIP review had PyTorch, torchvision, OpenCV, pandas and reportlab, but did not have Flask, MLflow or PyArrow installed. Consequently, the complete test suite could not pass in that environment. Install all `requirements.txt` dependencies and rerun tests locally before the final demonstration.

## Project documentation

- `docs/ARCHITECTURE.md` — system structure.
- `docs/DATASET.md` — dataset pipeline and data handling.
- `docs/PYTORCH_TRAINING.md` — model/training details.
- `docs/MLFLOW.md` — experiment tracking and model registry.
- `docs/EVALUATION.md` — recorded scientific evaluation and scope limitations.
- `docs/ML_AUDIT.md` — updated audit against the actual uploaded ZIP.
- `docs/VIVA_CURRENT.md` — current project-specific viva notes.

## Important limitations

1. The dataset archive and image files are not included in this ZIP; the manifests alone cannot recreate them.
2. The recorded metrics apply to the documented CIFAKE-style dataset and split. They do not establish performance on arbitrary web photographs, new image generators, edits, face swaps or spliced images.
3. The model's probabilities are model scores, not calibrated proof that an image is authentic.
4. The MLflow database and artifact folders are included, but the MLflow UI/model-loading command must be demonstrated after installing dependencies.
5. Windows PowerShell execution was not available in the audit environment; run the commands above on the target Windows machine before submission.
