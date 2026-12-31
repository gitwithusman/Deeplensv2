# Archived verification report

> Historical report included with the uploaded project. Its original environment-specific results were not rerun in this upgrade session. See `docs/UPGRADE_REPORT.md` for checks performed against the current modified workspace and for current limitations.

Environment: Linux sandbox, Python 3.11, PyTorch 2.15 (CPU), MLflow 3.18, Chromium (Playwright). **Not tested on Windows PowerShell 5.1.** No internet access to Kaggle/Hugging Face/PyTorch weights.
Evidence below comes from commands actually executed. "Smoke" = synthetic procedural images in an isolated workspace (never real data).

| Requirement | Status | Evidence |
|---|---|---|
| Dataset acquired/imported | **BLOCKED** | Kaggle/HF/CIFAR hosts unreachable from the build environment (HTTP probes). `scripts/download_dataset.py` (Kaggle token needed) and `scripts/import_dataset.py` are implemented; import tested by unit tests on local folders only. **You must run it** (see `data/README.md`). |
| REAL/FAKE folders populated | **BLOCKED** | `data/raw/REAL` and `FAKE` are intentionally empty in the deliverable; the Dataset page and API report "not prepared" (`test_missing_and_empty_dataset_are_reported_honestly`). |
| Dataset preparation | **PASS** (pipeline) | `ds.prepare()` validated 180/240/120 smoke images; rejects corrupted/tiny/duplicate/label-conflict files (`test_validation_rejects_bad_files`); statistics file written (`test_dataset_statistics_match_disk`). Not yet run on a real dataset. |
| splits.csv generated | **PASS** | `data/splits.csv` (path,label,group,split,sha1; relative paths) – `test_splits_use_portable_relative_paths`; reproducible seed and stratified grouped split – `test_group_split_no_leakage_reproducible_and_balanced`. |
| Dataset class | **PASS** | `ImageDataset` – shapes/dtype/labels, no augmentation outside training (`test_dataloader_shapes_and_shuffling`). |
| DataLoader | **PASS** | train shuffled (`RandomSampler`, order changes per epoch), val/test sequential; optional weighted sampler (`test_weighted_sampler_balances_classes`). |
| PyTorch nn.Module | **PASS** | `DeepLensNet`; real shapes `[32,3,224,224]→[32,C,7,7]→[32,C]→[32,2]` for 3 architectures (`python scripts/verify_shapes.py`, `test_model_shapes`). |
| Training loop | **PASS** | zero_grad/forward/loss/backward/step; loss falls on a learnable batch (`test_training_reduces_loss_and_modes`). |
| Validation loop | **PASS** | eval + no_grad; weights, BatchNorm stats and gradients untouched (`test_validation_never_updates_parameters`). |
| Model checkpoint | **PASS** | best checkpoint by validation F1; early stopping verified (`test_early_stopping_and_best_checkpoint`); round-trip (`test_checkpoint_roundtrip`). |
| Hyperparameter tuning | **PARTIAL** | Seeded random search over arch, lr, batch size, optimizer, weight decay, dropout is implemented and executed end to end (3-trial runs in tests and smoke workflow); selection by validation F1 and a one-time test evaluation are enforced by tests. **No real-data tuning was run** (no dataset). |
| Multiple MLflow runs | **PARTIAL** | 3 genuine MLflow runs created and verified per test session and in the browser run – on **synthetic** data only. |
| MLflow parameters | **PASS** | 16+ parameters verified on every run (`test_all_runs_logged_with_params_metrics_artifacts`). |
| MLflow metrics | **PASS** | epoch-level train/val loss, accuracy, precision, recall, F1, learning rate with correct steps. |
| MLflow artifacts | **PASS** | curves, validation confusion matrix/ROC/report, Grad-CAM samples, config, dataset metadata, logged model with signature. |
| Logged model loading | **PASS** | `models:/DeepLens-Detector@champion` loads and matches the checkpoint logits (`test_registry_champion_and_logged_model_matches_checkpoint`); fallback to checkpoint when MLflow is absent (`test_works_without_mlflow_using_checkpoint`). |
| Live image prediction | **PASS** | API + browser: upload → probabilities, model info, timestamp, Grad-CAM, report (`test_image_analysis_end_to_end`, e2e). Uses a **smoke** model here; real accuracy requires real training. |
| Audio detector Coming Soon | **PASS** | locked page, disabled controls, no file input, API returns 501, not connected to image model (`test_audio_detector_is_locked`). |
| Responsive frontend | **PASS** | no horizontal overflow on 16 pages at 360, 390 and 820 px; mobile menu works (browser test). |
| 3D design and animations | **PASS** | CSS-3D layered hero (`transform-style: preserve-3d`), reveal/counter/hover animations, reduced-motion verified (browser test). Visually reviewed in screenshots. |
| API integration | **PASS** | all pages call real endpoints; 38 API tests; empty-workspace sweep returns pending states, no 500s. |
| Automated tests | **PASS** | `pytest`: 27 ML-core + 38 API/site = **65 passed**; Chromium end-to-end: **120 passed, 0 failed** (`tests/e2e_browser.py`). |
| Documentation | **PASS** | README, `docs/` (ARCHITECTURE, PYTORCH_TRAINING, MLFLOW, DATASET, VIVA with code copied from source, audit, this report), `data/README.md`, in-site Documentation page. |
| Windows PowerShell 5.1 | **PARTIAL** | Commands use `python -m pip`, quoted paths, no `&&`; **not executed on Windows**. |
| Native system typography | **UPDATED** | Shared CSS and Chart.js now use a native system sans-serif stack. Static CSS/JS inspection passed in the current workspace; computed browser typography could not be rechecked because the backend dependencies were unavailable. |

## Remaining / externally blocked
1. Obtain a real dataset (Kaggle account/token or manual download) → `import_dataset.py` → `prepare_dataset.py`.
2. Run `python scripts/tune.py` on it (with internet for ImageNet weights, or `--no-pretrained`) to produce real MLflow runs and real metrics; then fill in the viva numbers from `reports/tuning/tuning_report.md`.
3. Run the commands on Windows PowerShell 5.1 and report any difference.
4. Image-model results on video frames and on images unlike the training data are not validated.
