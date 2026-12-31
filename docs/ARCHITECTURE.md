# Architecture
```
Browser (HTML · CSS · JS · Bootstrap · Chart.js — all bundled, no CDN)
   │  fetch / multipart
Flask  backend/app.py ── routes/ ── services/ ──► deeplens/ (ML core)
   │                                   ├─ model_service  : loads the champion model once (MLflow registry → fallback checkpoint)
   │                                   ├─ image_service  : validate → preprocess → inference → softmax → Grad-CAM → report
   │                                   ├─ dataset_service: inspects data/ on disk (counts, splits, leakage, corrupted files)
   │                                   ├─ mlflow_service / performance_service / dashboard_service / report_service / video_service
   └─ audio route    : locked (HTTP 501), deliberately independent of the image model
```
## Folders
| Path | Content |
|---|---|
| `run.py`, `backend/` | Flask app (`app.py`, `routes/`, `services/`, `utils/`) |
| `frontend/` | 17 HTML pages, `css/` (5 files), `js/`, `vendor/` (Bootstrap, Chart.js), `assets/` (logo, SVG illustrations) |
| `deeplens/` | ML core: `dataset`, `model`, `train`, `tuning`, `registry`, `evaluate`, `gradcam`, `inference`, `preprocessing`, `tracking`, `history`, `reports` |
| `scripts/` | `download_dataset`, `import_dataset`, `prepare_dataset`, `tune`, `train`, `evaluate`, `verify_environment`, `verify_shapes`, `smoke_test`, `make_smoke_data`, `audit_project` |
| `data/` | `raw/{REAL,FAKE}`, `processed/`, `splits.csv`, `metadata/`, `README.md` |
| `models/` | `best_model.pt`, `best_info.json`, `model_config.json`, `checkpoints/<run_id>.pt` |
| `reports/` | `<run_id>/` (curves, confusion matrix, report, Grad-CAM, evaluation.json), `tuning/`, `generated/` |
| `mlflow.db`, `mlartifacts/` | MLflow SQLite store and artifacts |
| `legacy_streamlit/` | the original Streamlit UI — reference only, not used |
`DEEPLENS_HOME` relocates every mutable folder (data, models, reports, MLflow, logs); the smoke test uses it so synthetic data can never mix with real data.

## Model lifecycle
`prepare_dataset.py` → `tune.py` (N trials = N MLflow runs, validation metrics only) → best run by validation F1 is **promoted**: checkpoint copied to `models/best_model.pt`, logged model registered as `DeepLens-Detector@champion`, then the **test split is evaluated once**. The website calls `registry.load_champion()` (registry → best run → local checkpoint) once per server process and reuses the model (thread lock for Grad-CAM hooks).

## API (JSON `{ok, data}` / `{ok:false, error:{code,message}}`)
`GET /api/health · /api/model/status · /api/model/metrics · /api/dataset/status · /api/dashboard · /api/mlflow/{status,experiments,runs,compare} · /api/experiments/report · /api/audio/status`
`POST /api/analyze/image · /api/gradcam · /api/analyze/video (job) · /api/audio/analyze (always 501)` · `GET /api/jobs/<id> · /api/reports/<id>` · `DELETE /api/dashboard/history`.
Status codes: 400 bad request, 413 too large, 415 wrong type/content, 422 undecodable/too small, 404 not found, 501 locked feature, 503 model not ready, 500 unexpected (logged to `logs/deeplens.log`).

## Security and privacy
Extension + magic-byte + size + dimension checks, server-generated temp names, client file names never used as paths, no server paths in responses, strict CSP (`script-src 'self'`), no third-party requests, uploads processed in memory (video temp files deleted), only metadata persisted (`data/history.jsonl`, reports with 30-day retention).
