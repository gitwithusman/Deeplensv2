# DeepLens technical audit (before the upgrade)
Audited: the project as it stood in this workspace (your uploaded zip, previously upgraded to a Flask site for face/video deepfake detection). Features were **verified by running them**, not assumed from file names. Your own folder may contain data/models I never saw — run `python scripts/audit_project.py` to audit it.

| Component | Class | Finding |
|---|---|---|
| Flask backend, API envelope, upload validation, reports, history | **Working** | covered by 38 API tests |
| Grad-CAM (last conv block) | **Working** | worked for EfficientNet only; generalised to any backbone |
| MLflow logging (params/metrics/plots/model) | **Needs improvement** | no registry, no logged-model loading, test split evaluated for **every** run, only 3 fixed runs |
| Training loop | **Needs improvement** | no early stopping, no scheduler, no class weights/AMP, single architecture, fixed optimiser, test metrics computed per run |
| Dataset pipeline | **Needs improvement** | face-crop oriented; absolute paths in `splits.csv` (not portable); no corruption/duplicate handling; split stats not stored; `data/raw` empty |
| Preprocessing | **Needs improvement** | face detection mandatory — wrong for whole-image AI-generated-image detection |
| Dataset acquisition | **Missing** | produced the errors `No images found under data/raw` and `splits.csv missing` with no way to fill the folders |
| Hyper-parameter search | **Missing** | only three hand-written configs |
| Registered/champion model + load from MLflow | **Missing** | inference used only an untracked local checkpoint |
| AI Audio Detector (locked) | **Missing** | |
| Viva / architecture documentation | **Missing** | |
| Frontend | **Needs improvement** | neon "template" look, Inter font, canvas/WebGL effects, deepfake wording |
| Video analysis | **Implemented, limited test** | tested with synthetic video only; kept as an experimental secondary page (image model on frames) |
| Dependencies | **Needs correction** | Streamlit still listed earlier; `opencv-python<5` pin needed; MLflow 3 model-logging format fixed earlier |

## What blocked a "complete" dataset here
The build environment cannot reach Kaggle, Hugging Face or the CIFAR-10 host (verified with HTTP probes), so **no real REAL/FAKE dataset could be downloaded**. DeepLens therefore ships the full acquisition/import/validation pipeline and refuses to claim a dataset until real image files exist.
