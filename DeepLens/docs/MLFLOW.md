# MLflow
* **Store:** SQLite `mlflow.db`, artifacts in `mlartifacts/`. **Experiment:** `DeepLens-AI-Image-Detection` (with a description). **Registry:** model `DeepLens-Detector`, alias `champion`.
* **Per run – parameters:** arch, lr, batch_size, epochs_max, optimizer, loss, weight_decay, dropout, label_smoothing, aug_strength, img_size, seed, pretrained_requested/loaded, scheduler, early_stopping_patience, balance, amp, device, subset, n_train/n_val/n_test, train_real/train_fake, dataset_fingerprint, input/output tensor shapes.
* **Per run – metrics (per epoch, `step` = epoch):** train_loss, val_loss, train_accuracy, val_accuracy, val_precision, val_recall, val_f1, val_roc_auc, val_log_loss, learning_rate, epoch_time_s. **Scalars:** training_duration_s, best_epoch, epochs_run, best_val_f1, best_val_loss. **Selected run only:** test_* metrics.
* **Per run – artifacts:** `evaluation/` (model_config.json, training_curves.png, confusion_matrix_validation.png, roc_curve_validation.png, classification_report_validation.txt, dataset_metadata.json, evaluation.json, Grad-CAM samples) and the logged **model** (signature + input example). Selected run adds `confusion_matrix_test.png`, `roc_curve_test.png`, `classification_report_test.txt`.
* **Tags:** `data_kind` (`real` or `smoke_test`), `selected_best`, `test_evaluated`, `early_stopped`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000   # http://localhost:5000
```
```python
import mlflow; mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model("models:/DeepLens-Detector@champion")      # or runs:/<run_id>/model
```
The website works without the MLflow UI and without MLflow itself (falls back to `models/best_model.pt`, status shown on the Experiments page).
