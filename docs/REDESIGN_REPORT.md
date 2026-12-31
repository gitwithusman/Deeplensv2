> **Update (model upgrade):** the model figures in this earlier report (MobileNetV3-Small, 91.9 % test accuracy) describe the *previous* champion. The deployed model is now EfficientNet-B0 (ImageNet weights, 64 px); see `docs/EVALUATION.md` for the measured comparison and `docs/ML_AUDIT.md` for the current pipeline audit.

# DeepLens — Premium upgrade report (December 2026)

Work was done directly on the existing project. The ML pipeline, API and tests were kept; the frontend was redesigned and the pipeline was audited.

## 1. UI/UX improvements
- **Typography system:** self-hosted **Inter** (text) and **Manrope** (headings), variable fonts, `font-display: swap`, no external font requests (strict CSP kept). Consistent scale, weights and letter-spacing in `css/brand.css`.
- **Light premium theme** kept consistent on all 18 pages: white canvas, glass surfaces, soft layered shadows, blue-to-violet accent, one motion system (shared easings and durations).
- **Homepage rewritten:** animated headline, 3D Three.js hero (REAL / FAKE cards, scanner frame, light particles), platform overview, *verified* core capabilities, "How DeepLens helps", technology cards limited to what the repository really imports, live demo, live model metrics, chatbot section, FAQ, call to action.
- **Detection experience:** drag-and-drop, type/size validation, measured upload progress, scanner tied to the real request, probabilities, Grad-CAM, estimate disclaimer, clear errors. Reused on the dashboard (images and videos).
- **Responsive:** checked at 1366, 820, 390 px (and 320-430 px for the home page): no horizontal overflow.

## 2. New features
- **About Us** (replaces *How It Works*): interactive 8-slide 3D-style walkthrough with keyboard, swipe, dots, progress bar and animated transitions; numbers are read live from the backend. `/how-it-works` redirects (301) to `/about`.
- **New logo** (lens ring + neural graph + scan line) with an animated inline version, static favicon and monochrome-safe gradient colours.
- **Logo page transition** (`js/transition.js`): shown only on real page navigation, ~0.25 s, never on anchors, downloads, new tabs or UI clicks, skipped with `prefers-reduced-motion`, safe with back/forward.
- **Dashboard workspace:** animated sidebar / mobile drawer, 5 views (Overview, Analyze, Model performance, Experiments, History), 3D metric cards, count-up numbers, chart transitions, confusion matrix, ROC, loss/accuracy curves, run comparison. All values come from the backend; empty states instead of placeholders.
- **Audit script** `scripts/audit_pipeline.py` -> `docs/ML_AUDIT.md`.
- Backend: `avg_confidence` and `confidence_bins` in the history summary.

## 3. Repaired existing features
- Dataset status reported "missing" for data in `data/datasets/extracted` (only `data/raw` was scanned) - fixed.
- `download_dataset.py --zip` now keeps a verified copy of the archive inside the project.
- Stale `/how-it-works` links removed; obsolete `color-scheme: dark` removed.
- Bugs found by browser testing and fixed: chat attachment preview element id; mobile drawer not closing on re-selecting a view; videos blocked when the browser could not preview their codec; hero stat text (`mobilenet_v3_small`) overflowing on phones; hero 3D fallback overflowing by a few pixels; chat/home input font below 16 px (mobile zoom).

## 4. The eight About Us slides
1 Introduction to DeepLens - 2 Dataset collection (CIFAKE, real counts) - 3 Data preprocessing (decode/validate, resize, normalise, tensor, augmentation) - 4 Dataset splitting and DataLoader (live split sizes, batch shape) - 5 Deep-learning model (architecture and tensor shapes) - 6 Training and optimisation (loop, scheduler, early stopping, live curve) - 7 MLflow tracking (live runs, selected run) - 8 Prediction and final results (inference path, real test metrics, limitations). Every statement was checked against the source; one wrong claim (early stopping metric) was found and corrected, and a test now guards it.

## 5. Technical audit summary (full evidence: `docs/ML_AUDIT.md`)
**51 PASS, 2 WARN, 0 FAIL.**
- Data: 19,972 valid images; train 14,197 / val 2,439 / test 3,336; no identical files across splits (re-hashed from disk), no shared source groups; evaluation data deterministic; train shuffled.
- Batch trace: `[64, 3, 64, 64]` -> MobileNetV3-small features -> pooled -> `[64, 2]` logits -> softmax; CrossEntropyLoss, untrained loss 0.69 as expected.
- Training: zero_grad -> forward -> loss -> backward -> step order verified in source and by a live step; validation runs in `eval()` with autograd disabled; best-F1 checkpoint restored; device handling present.
- Tuning: declared space (lr, batch size, optimizer, weight decay, dropout, architecture). **Only 2 runs were executed, chosen by hand, not a random search; the MobileNet run used lr 0.002 which is outside the declared lr list** (WARN). The selected model is the run with the best recorded validation F1 and is the one the app serves.
- MLflow: parameters, per-epoch metrics and artifacts logged; champion alias registered; logged model loads and matches the deployed checkpoint.
- Results: re-scoring the entire test split reproduces the stored metrics (accuracy 91.9 %, F1 0.920, ROC-AUC 0.974); train/validation gap is small (no meaningful over-fitting); README figures match.
- **Limitations (WARN):** trained from scratch for 8 epochs on a 20k-image CPU subset, no ImageNet weights; results describe 32-pixel CIFAKE-style images; about 8 % of test images are misclassified.

## 6. Test results
- `pytest`: **93 passed**.
- Headless Chromium: 18 pages x 3 viewports = 54 loads, 0 console errors, 0 failed requests, 0 px horizontal overflow, white background, WebGL scene rendering; transition verified (shown on navigation only, off with reduced motion, back/forward OK); dashboard views, drawer, image and video analysis, history, chatbot flows verified against API numbers.
- Not tested: GPU, Firefox/Safari, physical phones, Lighthouse, a real LLM API key.

## 7. Files
New: `frontend/css/{brand,about,dash3d}.css`, `frontend/js/{transition,about}.js`, `frontend/assets/fonts/*`, `scripts/audit_pipeline.py`, `docs/ML_AUDIT.md`, `reports/audit/audit.json`, `tests/test_redesign.py`.
Rewritten: `frontend/{about,dashboard,index}.html`, `frontend/js/dashboard.js`, `frontend/assets/logos/logo.svg`. Removed: `frontend/how-it-works.html`.
Modified: all other `frontend/*.html` (head), `frontend/js/{main,charts,detector,chatbot}.js`, `frontend/css/{3d,style}.css`, `backend/app.py`, `backend/services/dataset_service.py`, `deeplens/{history,acquire}.py`, `tests/test_backend.py`, `scripts/verify_environment.py`, `README.md`.
Earlier (previous iterations, still included): dataset downloader, chatbot, Three.js hero, real dataset and trained model.

## 8. Run
```powershell
cd "C:\Users\IT GENICS\Downloads\DeepLens-redesigned\DeepLens"
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py                      # http://127.0.0.1:8000
python scripts/audit_pipeline.py   # optional: re-run the ML audit
python -m pytest -q                # optional: tests
```
