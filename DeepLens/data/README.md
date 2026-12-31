# DeepLens dataset

DeepLens classifies images as **REAL** (authentic) or **FAKE** (AI-generated). This folder is where the images live; **DeepLens
does not ship any dataset**, and it never reports a dataset as present unless image files actually exist here.

```
data/raw/REAL/        authentic images            (.jpg .jpeg .png; sub-folders or "name (n).jpg" prefixes = source groups)
data/raw/FAKE/        AI-generated images
data/processed/       manifest.csv  rejected.csv  dataset_stats.json      (written by scripts/prepare_dataset.py)
data/splits.csv       path,label,group,split,sha1   (train / val / test, reproducible, no group in two splits)
data/metadata/        import_manifest.json, dataset_info.json              (what was imported / verified)
data/history.jsonl    analysis metadata from the website (no images)
```

## Recommended public dataset: CIFAKE
* **Name:** CIFAKE – Real and AI-Generated Synthetic Images
* **Source:** Bird, J.J. & Lotfi, A., *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access, 2024.
* **Download:** https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images  (free Kaggle account required)
* **Content (as published by the authors):** REAL = CIFAR-10 photographs, FAKE = Stable Diffusion v1.4 images, 32 x 32 pixels, 100,000 training + 20,000 test images, balanced.
* **Licence / usage:** read the licence and terms on the Kaggle page (and CIFAR-10's terms) before use. DeepLens does not redistribute it.
* **Limitations:** tiny images, one generator, CIFAR-style content. A high score here does not imply the model detects modern generators or large photographs.
* I could not download or verify this dataset from the build environment (no access to Kaggle); the counts above are the authors' published figures. The **Dataset** page of the website shows the counts that are really on *your* disk.

## Getting the data in (Windows PowerShell 5.1)
```powershell
# Option A - automatic (needs a Kaggle API token in %USERPROFILE%\.kaggle\kaggle.json)
python -m pip install kaggle
python scripts/download_dataset.py --max-per-class 5000        # 5000 per class keeps CPU training fast; omit for everything

# Option B - manual: download the zip from the link above, extract it, then
python scripts/import_dataset.py --source "C:\path\to\extracted\cifake" --name CIFAKE --max-per-class 5000

# Then validate, de-duplicate and split (seed 42, 70 / 15 / 15)
python scripts/prepare_dataset.py
python scripts/verify_environment.py --deep
```
Other REAL/FAKE collections (for example GenImage or ArtiFact) also work if you arrange them as `REAL/` and `FAKE/` folders,
but they have their own access terms - check them first.

## What preparation does
1. Scans `data/raw` and **decodes every image**; unreadable or tiny (< 16 px) files are rejected.
2. Removes **exact duplicates** (SHA-1 of the file) and images whose identical pixels appear under both labels.
3. Splits **by source group** (sub-folder, or the prefix of `name (n).jpg`, else the image itself), stratified per class, with a fixed seed, so related images never cross train/val/test.
4. Writes `splits.csv` (paths relative to the project, portable) and `dataset_stats.json` (counts, formats, sizes, rejected-by-reason, class weights).
5. Resizing, normalisation and augmentation happen in the PyTorch `Dataset` (not stored a second time): `deeplens/dataset.py`.
6. Class imbalance is handled by inverse-frequency **class weights** in the loss (or an optional `WeightedRandomSampler`).

## Synthetic smoke-test data
`python scripts/smoke_test.py` creates procedural shapes in a **separate** folder (`smoke_workspace/`) to prove the code runs. It is marked
`SMOKE_TEST_ONLY` and shown as such everywhere. It never touches this folder and its results mean nothing.
