# DeepLens Project Audit — uploaded ZIP review

**Audit target:** `DeepLens-Brand-Refined(1).zip`  
**Project:** DeepLens — AI-Based Real and Fake Image Detection System  
**Audit date:** 24 December 2026  
**Basis:** files and artifacts physically present in the uploaded ZIP, plus the teacher requirements pasted in the request. No separate teacher handout/rubric file was attached.

## Executive verdict

The ZIP contains a substantial, coherent PyTorch/Flask application and a trained EfficientNet-B0 checkpoint. The included MLflow SQLite database records eight completed experiment runs, two interrupted runs, and a READY model-registry version 2 with the `champion` alias. The saved best-run evaluation reports 96.70% accuracy, 97.21% precision, 96.30% recall, 96.75% F1 and 99.50% ROC-AUC on the project's original 3,336-image test split.

**The project is not fully reproducible from this ZIP as supplied.** The dataset archive and extracted image files are missing even though `data/splits.csv` and `data/processed/manifest.csv` reference 19,972 image paths. The saved checkpoint is present and can be loaded for inference, but retraining and independent re-evaluation require restoring the dataset. The audit environment also lacked Flask, MLflow and PyArrow, so the complete website/API and MLflow UI could not be launched here.

The homepage's **“Talk to your results”** promotional section and the detector's **“Discuss in chat”** button have been removed. The underlying chat API/service code has been retained to avoid deleting unrelated backend functionality.

## 1. Teacher requirements evaluation

Status meanings: **PASS** = directly verified from source/artifact or executed check; **PARTIAL** = implementation/evidence exists but a required live demonstration or reproducibility step remains; **INCOMPLETE** = required evidence is missing from the supplied ZIP.

### A. Data and Model — 1 mark

| Requirement | Status | Evidence / finding |
|---|---|---|
| Dataset class and DataLoader | PARTIAL | `deeplens/dataset.py` implements `ImageDataset` and `make_loaders`; train uses shuffling and augmentation, validation/test are deterministic and unaugmented. The referenced image files are absent from this ZIP, so a fresh real-data batch could not be loaded. |
| Train/validation/test split | PARTIAL | `data/splits.csv` has 19,972 manifest rows and records train/val/test membership. Referenced images are missing, so split integrity and leakage could not be independently re-hashed now. |
| `nn.Module` model | PASS | `deeplens/model.py` defines `DeepLensNet`; selected checkpoint metadata identifies EfficientNet-B0, 64 px, RGB, classes REAL=0 and FAKE=1. Checkpoint loaded successfully. |
| Tensor-shape trace | PASS | Selected architecture at 64 px: `[8,3,64,64]` → features `[8,1280,2,2]` → adaptive pool `[8,1280,1,1]` → flatten `[8,1280]` → logits `[8,2]` → softmax `[8,2]`. General shape script also executed successfully for all three supported architectures at 224 px. |
| Loss function | PASS | `CrossEntropyLoss` is appropriate for two raw logits and integer class indices; it must receive logits, not softmax probabilities. Training source uses this loss family. |
| Dataset reproducibility | INCOMPLETE | Dataset archive and extracted image files are not present. Manifests cannot replace source images. |

**Viva explanation:** a batch is a group of images. `B` is batch size; `3` is RGB channels; `S×S` is image resolution. The backbone converts pixels into feature maps, global average pooling reduces each channel to one value, and the linear head returns two logits.

### B. Training Loop — 1 mark

| Requirement | Status | Evidence / finding |
|---|---|---|
| `optimizer.zero_grad()` | PASS | `deeplens/train.py::train_one_epoch` clears old gradients before the batch forward pass. |
| Forward pass and loss | PASS | The model produces `[B,2]` logits and `CrossEntropyLoss` compares them with integer labels `[B]`. |
| `loss.backward()` | PASS | Back-propagation is present; CUDA mixed precision uses scaler-backed backward/step. |
| `optimizer.step()` | PASS | Optimizer update follows backward (or scaler step for AMP). |
| `model.train()` | PASS | Called at the start of each training epoch. |
| `model.eval()` and `torch.no_grad()` | PASS | Validation and prediction helpers switch to evaluation mode and disable gradient tracking. |
| Live full training rerun | PARTIAL | Source inspection and included records support the workflow, but a fresh training run could not be executed because the dataset is missing and MLflow package is absent in the audit environment. |

**Why `zero_grad()` matters:** PyTorch accumulates gradients by default. Without clearing them, the next batch's gradient is added to the previous batch's gradient, changing the intended update.

**Why `eval()` and `no_grad()` matter:** `eval()` changes dropout and batch-normalisation behavior; `no_grad()` avoids building a gradient graph and reduces memory/work during evaluation.

### C. Hyperparameter Tuning — 1 mark

**Database evidence:** 8 runs have status `FINISHED`; 2 additional runs have status `KILLED`. Only the 8 finished runs count as completed experiments.

| Completed run | Architecture | LR | Input size | Epoch budget | Best validation F1 |
|---|---|---:|---:|---:|---:|
| `pt-effnetb0-64-e6` | EfficientNet-B0 | 0.0005 | 64 | 6 | 0.9640 |
| `pt-effnetb0-96` | EfficientNet-B0 | 0.0005 | 96 | 3 | 0.9553 |
| `pt-effnetb0-64` | EfficientNet-B0 | 0.0005 | 64 | 3 | 0.9483 |
| `pt-resnet18-64` | ResNet18 | 0.0005 | 64 | 3 | 0.9366 |
| `mobilenetv3s-scratch-64` | MobileNetV3-Small | 0.002 | 64 | 8 | 0.9130 |
| `resnet18-scratch-64` | ResNet18 | 0.001 | 64 | 8 | 0.9101 |
| `pt-effnetb0-32` | EfficientNet-B0 | 0.0005 | 32 | 3 | 0.9053 |
| `pt-mobilenetv3s-64` | MobileNetV3-Small | 0.0005 | 64 | 3 | 0.8878 |

**What actually varied:** architecture (MobileNetV3-Small, ResNet18, EfficientNet-B0), learning rate (0.001, 0.002, 0.0005), input size (32, 64, 96) and epoch budget (3, 6, 8).

**What was effectively fixed in the recorded runs:** batch size 64, AdamW, weight decay 0.0001 and dropout 0.2. The source code declares a wider search space (batch size 16/32/64, optimizers Adam/AdamW/SGD, weight decay 0/0.0001/0.01, dropout 0.2/0.5), but the completed records do not show a full exploration of all those dimensions. Do not claim every declared dimension was tuned.

**Selection rule:** highest validation F1; validation loss breaks ties. The test split is not used for model selection. The highest recorded validation F1 is the selected `pt-effnetb0-64-e6` run (0.9640).

### D. MLflow Tracking — 1 mark

| Requirement | Status | Evidence / finding |
|---|---|---|
| MLflow experiment database | PASS | `mlflow.db` is included; SQLite inspection found experiment `DeepLens-AI-Image-Detection`. |
| Run history | PASS | 8 FINISHED and 2 KILLED records are present in the experiment. |
| Parameters and metrics | PASS | SQLite tables contain parameters and latest/per-epoch metrics, including architecture, LR, batch size, optimizer, weight decay, dropout, train/validation losses and metrics, best epoch and test metrics for selected evaluated runs. |
| Artifacts | PASS | `mlartifacts/` contains per-run evaluation artifacts, plots, Grad-CAM examples and MLflow model artifacts. |
| Registry champion | PASS | Registered model `DeepLens-Detector`, version 2, status READY; alias `champion` points to version 2 and run `9ce12f43841e488da939dee77e80e2e9`. |
| MLflow UI live launch | PARTIAL | Not launched in the audit environment because the `mlflow` Python package was not installed. |
| Load model via MLflow Python API | PARTIAL | Registry metadata and model artifacts are present, but `mlflow.pytorch.load_model(...)` was not executed in this environment. The local `models/best_model.pt` checkpoint did load successfully. |

Commands for the viva:
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```
```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/DeepLens-Detector@champion")
```

### E. Results — 1 mark

**Selected run:** `pt-effnetb0-64-e6`, run ID `9ce12f43841e488da939dee77e80e2e9`.

| Test metric | Saved result |
|---|---:|
| Accuracy | 96.70% |
| Precision | 97.21% |
| Recall | 96.30% |
| F1 | 96.75% |
| ROC-AUC | 99.50% |
| Test size | 3,336 |

These are saved project results, not newly measured audit results. The `best_info.json` and per-run `evaluation.json` agree on the selected run's key metrics.

**Loss curve evidence (6 epochs):**

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 1 | 0.4794 | 0.4010 |
| 2 | 0.2672 | 0.1860 |
| 3 | 0.1549 | 0.1485 |
| 4 | 0.0999 | 0.1283 |
| 5 | 0.0673 | 0.1206 |
| 6 | 0.0491 | 0.1142 |

Validation loss decreases at every recorded epoch and reaches its minimum at epoch 6. There is **no visible overfitting onset in these six recorded epochs**. It would be inaccurate to point to an epoch where overfitting starts. The training/validation gap grows, but validation loss and validation F1 continue improving through the final recorded epoch.

**Important domain limitation:** the model configuration identifies CIFAKE-style 32×32 source imagery as the validated domain. The saved results do not prove generalisation to arbitrary large photographs or unseen generators. `docs/EVALUATION.md` itself warns against a universal-detector claim.

## 2. Project-wide audit

### Confirmed strengths

- Clear separation of model, dataset, training, evaluation, tracking, backend and frontend code.
- Checkpoint is present and was loaded successfully; a forward pass on a synthetic tensor returned two-class softmax output.
- Shape-verification script ran successfully for MobileNetV3-Small, ResNet18 and EfficientNet-B0.
- Python source compilation completed successfully.
- Training code contains the expected zero-grad → forward → loss → backward → optimizer-step sequence.
- Validation uses evaluation mode and no-grad.
- MLflow database, run records, registered model and artifacts are present.
- The homepage chat promotion has been removed without deleting the main image detector.

### Problems and limitations found

1. **Dataset absent:** `data/datasets/real_fake_dataset.zip` and `data/datasets/extracted/` are missing. The 19,972 manifest rows point to paths that are not included. Fresh data loading, re-hashing, retraining and independent test evaluation are blocked until the dataset is restored.
2. **Historical tuning report was stale:** the original `reports/tuning/tuning_report.json` described only two older runs and did not match the eight completed runs in the included MLflow database. It has been regenerated from the database, with the two killed runs separated.
3. **Historical audit report was stale:** the previous `docs/ML_AUDIT.md` reported that the dataset folders and archive were present. That statement does not match the actual uploaded ZIP. This audit replaces the old claims with the current file-level findings.
4. **Environment dependencies absent in the audit sandbox:** Flask, MLflow and PyArrow were not installed. The complete API/UI test suite and MLflow UI/model-loader demo could not be executed here.
5. **Full test-suite result in the audit environment:** 43 passed, 5 failed and 64 errors. The observed errors were dominated by missing Flask/MLflow; the PyArrow-dependent dataset-mirror test also failed because PyArrow was absent. This is not evidence that all application tests pass.
6. **Windows not tested:** Windows PowerShell commands are documented, but the project was not run on the user's Windows machine.
7. **Scope of model:** current recorded evidence is CIFAKE-domain evidence; arbitrary high-resolution web photos and other image generators require additional independent evaluation.

### Safe cleanup and changes

- Removed the homepage section with `id="chatbot"` and its “Talk to your results” content, links, questions and assistant-mode panel.
- Removed the homepage “AI Chatbot” feature card and the detector's “Discuss in chat” button.
- Removed the chatbot wording from the homepage meta description.
- Retained chat API/service modules and their tests to avoid destructive removal of backend code that may be reused or separately tested.
- Regenerated `reports/tuning/tuning_report.json` and `.md` from the actual SQLite run records.
- Replaced the stale `docs/ML_AUDIT.md` with this evidence-based audit.
- Updated the root README so it no longer claims the missing dataset archive is bundled.
- No trained model, checkpoint, MLflow database, artifact, dataset manifest, dependency or configuration was deleted.

## 3. Commands executed during this audit

| Check | Result |
|---|---|
| Python `compileall` | PASS |
| `scripts/verify_shapes.py` | PASS |
| Load `models/best_model.pt` | PASS |
| Forward pass on `[1,3,64,64]` tensor and softmax | PASS |
| Inspect SQLite experiment/run/registry records | PASS |
| Full `pytest -q` in audit environment | BLOCKED/PARTIAL: 43 passed, 5 failed, 64 errors due missing packages and one optional PyArrow engine |
| Real dataset re-hash and fresh training | BLOCKED: dataset images absent |
| Flask web/API live run | BLOCKED: Flask absent in audit environment |
| MLflow UI and Python model-loader live run | BLOCKED: MLflow absent in audit environment |
| Windows PowerShell run | NOT TESTED |

## 4. What remains before final university demonstration

1. Restore the CIFAKE dataset archive and extracted folders; verify the manifest paths exist.
2. Install all dependencies from `requirements.txt` in the target virtual environment.
3. Run `python scripts/prepare_dataset.py` and `python scripts/audit_pipeline.py --quick`.
4. Run `python -m pytest -q` again and resolve any failures that remain after dependency installation.
5. Launch the Flask application and demonstrate image upload, model inference, Grad-CAM and report generation.
6. Launch MLflow UI; open the best run, compare completed runs, show artifacts and load `models:/DeepLens-Detector@champion`.
7. If the teacher expects a fresh reproducible training demonstration, run the documented tuning command on the restored dataset and preserve the new run IDs and metrics.
8. Run all commands on the Windows machine that will be used for the viva.

## Final assessment

DeepLens has a real model checkpoint, a credible training implementation, recorded experiment history and meaningful evaluation artifacts. It is **not yet a fully reproducible submission from this ZIP alone** because the source dataset files are missing and live application/MLflow demonstrations were not possible in the audit environment. The recorded metrics and run history should be described as saved project evidence, not as newly reproduced results.
