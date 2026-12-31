# DeepLens — scientific evaluation

Generated 2026-12-19T15:54:12 by `python scripts/evaluate.py --scientific <run ids>` from the files in this repository (results: `reports/evaluation/scientific_evaluation.json`, `efficiency.json`). Everything below is measured; nothing is estimated or copied from papers. Hardware: 1 CPU core, no GPU.

## 1. Verdict

The previous champion (MobileNetV3-Small trained from scratch, 64 px) was **replaced** by **EfficientNet-B0 with ImageNet weights, 64 px, fine-tuned for 6 epochs**, because the measured evidence is decisive on CIFAKE: on 19,941 official CIFAKE test images accuracy rose from 92.04% to 97.06%, the false-positive rate (genuine called FAKE) fell from 7.06% to 2.72%, the false-negative rate from 8.87% to 3.17%, and ROC-AUC rose from 0.9762 to 0.9957; the confidence intervals do not overlap. Selection used the **validation** split only; the test data were read for reporting.

**Scope of the claim.** Everything above holds for *CIFAKE-style images* (CIFAR-10 photographs versus Stable Diffusion v1.4 images, 32 x 32 px). Section 9 shows that on real, large photographs **both models produce many false FAKE results and the selected model is not better there at the plain 0.5 boundary** (a six-photograph probe, so inconclusive), and Section 8 shows that both models are fragile to blur and down-scaling. DeepLens is therefore **not** a universal AI-image detector, and the platform declares images above 64 px outside the validated domain (UNCERTAIN) by default.

## 2. Data actually used

- Archive: CIFAKE, `data/datasets/real_fake_dataset.zip` — 120,000 images (train 100,000, test 20,000; REAL = CIFAR-10, FAKE = Stable Diffusion v1.4). Source: Kaggle `birdy654/cifake-real-and-ai-generated-synthetic-images` (supplied by the user).
- Working subset (random, seeded; 10,000 images per class requested): after validation **19,972** images; train 14,197 / validation 2,439 / test 3,336. 28 exact duplicates were removed (also across splits). Re-hashing every file confirmed no identical file occurs in two splits (`scripts/audit_pipeline.py`).
- **Final evaluation set:** the full official test folder, read directly from the archive: 19,941 images after dropping 59 whose bytes also occur in train/validation. Of these, 3,337 are the project's original test split and **16,604 were never used for training, validation or any earlier evaluation** ("unseen holdout").
- Not available in this environment (no network access to Kaggle, Hugging Face, Zenodo): GenImage, FaceForensics++, Celeb-DF, DFDC, WildDeepfake and any other generator or camera dataset. **No generalisation claim beyond CIFAKE can be made from these results.**

## 3. Reproduction of the original model

| Metric | Documented (original split, n=3,336) | Re-scored here (same split, plain argmax, no calibration) |
|---|---|---|
| Accuracy | 91.91% | 91.97% |
| Precision | 92.72% | 92.89% |
| Recall | 91.30% | 91.25% |
| F1 | 92.01% | 92.06% |
| ROC-AUC | 97.38% | 97.61% |

The documented metrics are reproduced within 0.25 points. This re-scoring uses the deployed baseline pipeline, which includes flip-averaging, on 3,337 images (the 3,336 documented test images plus one file the original preparation had excluded as a duplicate); the earlier `scripts/audit_pipeline.py` run re-scored the plain checkpoint and matched the stored metrics within 0.2 points.

## 4. Controlled architecture and resolution comparison (validation split)

Same training/validation split, optimiser (AdamW, lr 5e-4, wd 1e-4, cosine schedule), batch 64, dropout 0.2, seed 42, gradient clipping 1.0, 1 head-only warm-up epoch then full fine-tuning, identical augmentation. Pretrained rows used ImageNet weights (hash-checked, mapped onto torchvision backbones with a verified exact numerical match). Latency/memory: 1 CPU thread, batch 1, flip-averaging off, fresh process per model. Timing noise is large on this shared single core: the two EfficientNet-B0 64 px rows are the same network yet differ by about 50 % (8.0 vs 12.5 ms).

| Model | ImageNet weights | Epochs | Best val F1 | Train time (min) | Parameters | Latency (batch 1) | Throughput (img/s) | Extra memory |
|---|---|---|---|---|---|---|---|---|
| MobileNetV3-Small, 64 px (old champion) | no | 8 | 0.9130 | 8.7 | 0.93 M | 5.4 ms | 1260 | 236 MB |
| ResNet18, 64 px | no | 8 | 0.9101 | 27.4 | 11.18 M | 8.9 ms | 258 | 364 MB |
| MobileNetV3-Small, 64 px | yes | 3 | 0.8878 | 2.6 | 0.93 M | 3.2 ms | 1604 | 236 MB |
| ResNet18, 64 px | yes | 3 | 0.9366 | 7.8 | 11.18 M | 9.8 ms | 244 | 363 MB |
| EfficientNet-B0, 32 px (native) | yes | 3 | 0.9053 | 4.5 | 4.01 M | 12.0 ms | 376 | 260 MB |
| EfficientNet-B0, 64 px | yes | 3 | 0.9483 | 8.5 | 4.01 M | 8.0 ms | 214 | 468 MB |
| EfficientNet-B0, 96 px | yes | 3 | 0.9553 | 20.2 | 4.01 M | 12.2 ms | 86 | 737 MB |
| **EfficientNet-B0, 64 px, 6 epochs (selected)** | yes | 6 | 0.9640 | 20.3 | 4.01 M | 12.5 ms | 190 | 468 MB |

**Findings.** (1) With ImageNet weights ResNet18 beats its own 8-epoch scratch run after only 3 epochs (0.937 vs 0.910), but MobileNetV3-Small does not in a 3-epoch budget (0.888 vs the scratch model's 0.913). No scratch EfficientNet-B0 was trained, so the benefit of pretraining for that architecture is not isolated. (2) EfficientNet-B0 is the strongest architecture at equal budget (0.948 vs 0.937 vs 0.888 at 64 px). (3) Resolution: CIFAKE is natively 32 x 32, so up-scaling adds no information, yet 32 px scored 0.905, 64 px 0.948 and 96 px 0.955 — larger inputs help because the pretrained network works at a different scale, with diminishing returns for 2.4x the training time and 2.5x lower throughput. Training 64 px for 6 epochs (0.964) beat 96 px for 3 epochs (0.955) at a lower inference cost, so epochs mattered more than resolution here. There is no evidence that 64 px discards information the model uses (96 px adds only 0.7 points); 128 px and longer 96 px runs were not tried (CPU time). (4) The comparison is single-seed; differences of about 0.5 points between runs are within what a second seed could change.

## 5. Calibration and the REAL / FAKE / UNCERTAIN policy

Fitted on the **validation split only** (n = 2439). Temperature scaling of the binary logit difference; thresholds chosen so that, on validation data, at most 1 % of genuine images would be called FAKE and at most 5 % of fake images called REAL (a cost-sensitive choice: falsely accusing a genuine photograph is treated as the costlier error). Flip-averaging (TTA) was kept for both models because it improved validation log-loss.
|  | Old champion | Selected model |
|---|---|---|
| Temperature T | 1.278 | 1.590 |
| ECE on validation, before -> after | 0.0275 -> 0.0161 | 0.0150 -> 0.0082 |
| Brier on validation, before -> after | 0.0640 -> 0.0630 | 0.0259 -> 0.0256 |
| REAL if P(FAKE) <= | 0.2709 | 0.6499 |
| FAKE if P(FAKE) >= | 0.9177 | 0.9014 |
| Flip-averaging (TTA) | True | True |

Scores are calibrated model outputs, **not** guarantees: a calibrated 90 % means that, on images like the validation data, about 90 % of images with that score were FAKE.

## 6. Independent test results (CIFAKE)

### Full official test

| Model | n | Accuracy [95% CI] | Precision | Recall (sensitivity) | F1 | ROC-AUC [95% CI] | PR-AUC | False-positive rate [CI] | False-negative rate [CI] | Specificity | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Old champion | 19,941 | 92.04% [91.65, 92.40] | 92.77% | 91.13% | 91.94% | 0.9762 [0.9744, 0.9780] | 0.9761 | 7.06% [6.57, 7.58] | 8.87% [8.33, 9.45] | 92.94% | 0.0077 | 0.0587 |
| Selected model | 19,941 | 97.06% [96.81, 97.28] | 97.25% | 96.83% | 97.04% | 0.9957 [0.9952, 0.9963] | 0.9957 | 2.72% [2.42, 3.06] | 3.17% [2.84, 3.53] | 97.28% | 0.0055 | 0.0224 |

### Original test split (previously evaluated)

| Model | n | Accuracy [95% CI] | Precision | Recall (sensitivity) | F1 | ROC-AUC [95% CI] | PR-AUC | False-positive rate [CI] | False-negative rate [CI] | Specificity | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Old champion | 3,337 | 91.97% [91.00, 92.84] | 92.89% | 91.25% | 92.06% | 0.9761 [0.9726, 0.9802] | 0.9762 | 7.28% [6.12, 8.65] | 8.75% [7.50, 10.19] | 92.72% | 0.0133 | 0.0588 |
| Selected model | 3,337 | 96.94% [96.30, 97.48] | 97.45% | 96.54% | 96.99% | 0.9957 [0.9944, 0.9969] | 0.9957 | 2.63% [1.96, 3.53] | 3.46% [2.70, 4.44] | 97.37% | 0.0072 | 0.0227 |

### Unseen holdout (never used before)

| Model | n | Accuracy [95% CI] | Precision | Recall (sensitivity) | F1 | ROC-AUC [95% CI] | PR-AUC | False-positive rate [CI] | False-negative rate [CI] | Specificity | ECE | Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Old champion | 16,604 | 92.05% [91.63, 92.45] | 92.75% | 91.10% | 91.92% | 0.9762 [0.9743, 0.9780] | 0.9761 | 7.02% [6.49, 7.58] | 8.90% [8.30, 9.53] | 92.98% | 0.0074 | 0.0586 |
| Selected model | 16,604 | 97.08% [96.81, 97.32] | 97.21% | 96.89% | 97.05% | 0.9957 [0.9951, 0.9963] | 0.9958 | 2.74% [2.41, 3.11] | 3.11% [2.75, 3.50] | 97.26% | 0.0057 | 0.0224 |

Metrics above use the calibrated probability with the 0.5 boundary; FAKE = positive class. Intervals: Wilson (proportions) and bootstrap (AUC).

### Effect of the three-outcome policy (full official test)

| Model | Images decided | Accuracy on decided images | Genuine called FAKE | Genuine called UNCERTAIN | Fake called REAL | Fake called UNCERTAIN |
|---|---|---|---|---|---|---|
| Old champion | 80.3% | 96.74% | 0.99% | 12.7% | 4.26% | 26.6% |
| Selected model | 95.9% | 97.22% | 0.61% | 1.1% | 4.74% | 7.1% |

The policy trades coverage for fewer false accusations: abstaining on the uncertain band lowers the false-positive rate of the selected model from 2.72% to 0.61% on genuine images, at the cost of leaving 4.1% of images undecided.

## 7. Calibration on the test set

| Model | ECE raw -> calibrated | Brier raw -> calibrated |
|---|---|---|
| Old champion | 0.0165 -> 0.0077 | 0.0591 -> 0.0587 |
| Selected model | 0.0107 -> 0.0055 | 0.0226 -> 0.0224 |

## 8. Robustness (1,500 unseen test images, perturbation applied before preprocessing)

Accuracy / false-positive rate / false-negative rate at the 0.5 boundary, and the share of images the policy leaves UNCERTAIN.

| Perturbation | Old champion: acc / FPR / FNR | UNC | Selected: acc / FPR / FNR | UNC |
|---|---|---|---|---|
| clean | 91.6% / 7.8% / 9.0% | 19% | 96.9% / 3.0% / 3.2% | 4% |
| JPEG q90 | 92.1% / 7.1% / 8.7% | 19% | 97.0% / 2.8% / 3.2% | 4% |
| JPEG q70 | 92.6% / 8.3% / 6.3% | 18% | 97.1% / 3.2% / 2.5% | 3% |
| JPEG q50 | 91.9% / 9.9% / 6.2% | 22% | 95.6% / 3.8% / 5.1% | 8% |
| JPEG q30 | 89.9% / 5.9% / 14.7% | 21% | 93.3% / 1.9% / 12.0% | 9% |
| resize x0.75 | 82.0% / 1.5% / 36.4% | 27% | 86.0% / 0.4% / 29.2% | 9% |
| resize x0.5 | 76.1% / 1.6% / 48.7% | 27% | 70.3% / 0.3% / 62.6% | 8% |
| blur s=0.6 | 81.5% / 1.3% / 37.7% | 29% | 82.1% / 0.5% / 37.2% | 9% |
| blur s=1.0 | 72.3% / 2.4% / 55.9% | 29% | 59.7% / 0.0% / 85.3% | 3% |
| noise s=5 | 90.1% / 5.3% / 15.1% | 22% | 95.8% / 4.4% / 3.9% | 7% |
| noise s=10 | 85.3% / 4.2% / 26.4% | 26% | 88.9% / 7.5% / 15.2% | 11% |
| brightness x0.7 | 85.3% / 5.1% / 25.5% | 25% | 96.2% / 3.0% / 4.7% | 6% |
| brightness x1.3 | 88.1% / 7.2% / 17.1% | 20% | 95.1% / 3.8% / 6.2% | 4% |
| contrast x0.7 | 78.6% / 1.3% / 43.9% | 27% | 92.9% / 0.9% / 14.0% | 9% |
| crop 80% | 83.2% / 2.4% / 32.9% | 26% | 83.8% / 0.8% / 33.4% | 9% |

**Reading.** Accuracy of the selected model is higher under JPEG compression, noise and brightness/contrast changes (its false-positive rate under strong noise, 7.5 %, is higher than the old model's 4.2 %). Both models lose a large share of fake images after blur, down-scaling and cropping (false-negative rates of 29-85 % at the stronger settings), and the selected model is *worse* than the old one at the strongest blur (59.7 % vs 72.3 % accuracy) and at 0.5x resize (70.3 % vs 76.1 %). These perturbations remove the high-frequency generation traces both models rely on. Training with stronger resize/blur augmentation was not tested (CPU budget); it is the most promising next experiment. The false-positive rate stays at or below 7.5 % in every case, so the dominant failure is missed fakes, not false accusations. The UNC column is the average of the share of genuine and of fake images left UNCERTAIN.

## 9. Real photographs and out-of-distribution inputs (probes, not benchmarks)

Only 6 real photographs exist offline (scikit-image: astronaut, cat, coffee, rocket, camera, coins); each was cut into 40 random crops at 5 resolutions, so crops are *not* independent and the intervals would be very wide. Every item below is a genuine photograph, so any FAKE is a false positive.

| Crop size | Old champion: FAKE at 0.5 / FAKE by policy / UNCERTAIN | Selected: FAKE at 0.5 / FAKE by policy / UNCERTAIN |
|---|---|---|
| 32 px | 49% / 21% / 37% | 75% / 52% / 18% |
| 64 px | 67% / 55% / 18% | 84% / 30% / 42% |
| 128 px | 67% / 55% / 18% | 84% / 29% / 43% |
| 256 px | 68% / 55% / 18% | 84% / 29% / 42% |
| 512 px | 68% / 55% / 18% | 83% / 26% / 45% |

**Reading.** On real photographs both models call a large share FAKE at *every* resolution, including a CIFAKE-like 32 px, so the failure is a distribution shift (content, sharpness, processing), not merely image size. At the plain 0.5 boundary the selected model is *worse* than the old one here (75-84 % of real-photo crops called FAKE vs 49-68 %). Because of its uncertain band its policy produces fewer FAKE verdicts at 64 px and above (26-30 % vs 55 %), but more at 32 px (52 % vs 21 %). With only six source photographs this is a warning, not a measurement: it shows that the CIFAKE improvement should not be assumed to carry over to real-world photographs. This is why the platform marks images larger than 64 px as outside the validated domain and answers UNCERTAIN (scores are still shown). The check can be disabled with `DEEPLENS_DOMAIN_MAX_SIDE=0` at the user's own risk.

### Out-of-distribution inputs (all non-AI, so FAKE is wrong)

| Input type | n | Old: FAKE / UNCERTAIN | Selected: FAKE / UNCERTAIN |
|---|---|---|---|
| Gaussian noise 64px | 60 | 100% / 0% | 0% / 65% |
| uniform grey 64px | 60 | 0% / 58% | 2% / 85% |
| text page (document) | 2 | 0% / 50% | 0% / 50% |
| microscopy / medical | 3 | 0% / 33% | 33% / 0% |
| astronomy | 2 | 0% / 0% | 0% / 50% |
| texture (grass/brick/gravel) | 3 | 0% / 0% | 100% / 0% |

The selected model abstains on noise and flat images, but textures, documents, microscopy and astronomy images still draw FAKE verdicts (few samples each). Content-type detection is not implemented; only resolution, size and uniformity are checked.

## 10. Efficiency

See the table in Section 4. The deployed pipeline uses flip-averaging (two forward passes), so end-to-end CPU latency is about twice the batch-1 figure; the selected model remains real-time on one CPU core (12.5 ms per forward pass).

## 11. Task scope

| Task | Status |
|---|---|
| AI-generated image detection (whole image) | **Supported, validated on CIFAKE only** |
| Face-manipulation / face-swap detection | Not supported — no data or model (FaceForensics++, Celeb-DF, DFDC unavailable here). API returns `422 unsupported_task`. |
| General editing / splicing / inpainting detection | Not supported — same reason. |
| Video | Image model applied to sampled frames, aggregated with the same thresholds; frames of one video are correlated; **not** a validated video-deepfake detector. |

Forensic branches (frequency analysis, ELA, noise residuals) were **not** added: no external data exist to show they generalise, and the CNN already uses these cues implicitly. Test-time augmentation was kept (it improved validation log-loss); ensembles were not built (cost not justified without evidence). Focal loss was not tested.

## 12. Limitations (read before relying on a result)

- Trained and evaluated on one dataset (CIFAKE: 32 x 32 px, one generator). Other generators, resolutions, cameras, social-media recompression and edited photographs are unmeasured; the real-photograph probe shows high false-positive rates outside the CIFAKE domain.
- Fake images that are blurred or down-scaled are often missed (Section 8).
- Single training seed per configuration; 3 or 6 epochs on a 14,197-image training subset (CPU only). More data, more epochs and stronger augmentation would likely help.
- Only 6 offline real photographs for the photograph probe; those intervals are extremely wide.
- Thresholds and temperature come from 2,439 validation images; they are estimates and may drift on other data.
- GPU inference and mixed precision are implemented but untested here (no GPU).

## 13. Reproduce
```powershell
python scripts/download_dataset.py --zip "C:\path\archive.zip"        # verified copy + train/validation/test folders
python scripts/prepare_dataset.py
python scripts/tune.py ...                                              # or train with deeplens.train.train(cfg)
python scripts/evaluate.py --calibrate RUN_ID --max-fpr 0.01 --max-fnr 0.05 --max-side 64   # validation only
python scripts/evaluate.py --efficiency RUN_ID ...
python scripts/evaluate.py --scientific OLD_RUN_ID NEW_RUN_ID
python scripts/evaluate.py --promote NEW_RUN_ID
python scripts/audit_pipeline.py
```