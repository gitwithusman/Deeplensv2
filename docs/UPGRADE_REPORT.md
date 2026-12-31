# DeepLens correction and verification report

Updated 24 December 2026.

- Removed the homepage `Talk to your results` section, `AI Chatbot` feature card and detector `Discuss in chat` button.
- Retained core image detection, trained checkpoint, Grad-CAM, training, evaluation, reports, MLflow and backend services.
- Rebuilt `reports/tuning/tuning_report.json` and `.md` from the included MLflow SQLite database. Eight completed runs and two killed runs are distinguished.
- Replaced stale audit claims in `docs/ML_AUDIT.md` with current evidence.
- Updated `README.md` to state clearly that the source dataset archive and extracted images are not present in this ZIP.
- Verified Python compilation, architecture shape checks, checkpoint loading, a tensor forward pass and SQLite experiment/registry records.

Not completed in this environment: restoring the absent dataset, running a new training/evaluation cycle, launching Flask, launching MLflow UI, using the MLflow Python model loader, full dependency-complete pytest, and Windows PowerShell verification. See `docs/ML_AUDIT.md` for the detailed evidence and remaining steps.
