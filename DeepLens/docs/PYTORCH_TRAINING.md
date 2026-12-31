# PyTorch training details
**Pipeline:** `splits.csv` → `ImageDataset` (cv2 read → resize S×S → augment (train only) → normalise → tensor) → `DataLoader` (batch, shuffle train) → `DeepLensNet` (backbone → global average pool → Dropout → Linear(C, 2)) → `CrossEntropyLoss(weight, label_smoothing)` → optimizer → scheduler → early stopping → best checkpoint.

| Technique | Applied? | Notes |
|---|---|---|
| Transfer learning (ImageNet) | yes, optional | `--no-pretrained` or automatic honest fallback; logged as `pretrained_loaded` |
| Data augmentation | yes (train only) | flip, mild crop, JPEG, blur, brightness/contrast; strength `aug_strength` (0–1). JPEG/blur are mild because compression can itself be a cue in some datasets |
| Weight decay | yes | tuned (0, 1e-4, 1e-2) |
| Dropout | yes | in the head; tuned (0.2, 0.5) |
| Class weighting | yes | inverse frequency; `--balance sampler` option exists (WeightedRandomSampler) |
| LR scheduling | yes | `ReduceLROnPlateau` on validation loss (factor 0.5, patience 1); `cosine`/`none` available |
| Early stopping | yes | on validation F1, patience 3 (configurable) |
| Mixed precision | CUDA only | `torch.autocast` + `GradScaler` when a GPU is present; skipped on CPU where it gives no benefit |
| Reproducibility | yes | seeds for python/numpy/torch/CUDA; seeded DataLoader generator and group split |
| Larger / ensemble models, label-noise tricks | no | no demonstrated benefit for this project size |

**CPU defaults:** `--img-size 96–128`, `--subset 3000` (train images per class), `num_workers=0`. A full 224 px run over 100 000 images on CPU takes hours; start small, then scale.
**Tensor shapes:** see `docs/VIVA.md` (section A) — `[B,3,S,S] → [B,C,S/32,S/32] → [B,C] → [B,2]`.
**Selection:** validation F1 (tie: validation loss). The test split is evaluated once, after selection (`tuning.final_test_evaluation`).
