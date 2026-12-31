"""Check the whole installation: Python packages, GPU, model, MLflow, dataset, frontend files.
  python scripts/verify_environment.py          quick check
  python scripts/verify_environment.py --deep   also opens every image, finds duplicates and writes data/metadata/*.json
Exit code 0 = ready to run (a missing trained model/dataset is reported but is not a startup failure)."""
import argparse, importlib, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"
problems = 0

def line(s, msg):
    global problems
    print(f"{s} {msg}")
    if s == FAIL: problems += 1

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--deep", action="store_true"); a = ap.parse_args()
    print(f"DeepLens environment check — Python {platform.python_version()} on {platform.system()}\n")
    line(OK if sys.version_info >= (3, 9) else FAIL, "Python >= 3.9")
    for mod, pipname, critical in [("torch", "torch", 1), ("torchvision", "torchvision", 1), ("cv2", "opencv-python<5", 1), ("numpy", "numpy", 1), ("pandas", "pandas", 1), ("sklearn", "scikit-learn", 1),
                                   ("PIL", "Pillow", 1), ("flask", "flask", 1), ("matplotlib", "matplotlib", 1), ("mlflow", "mlflow", 0), ("waitress", "waitress", 0)]:
        try:
            m = importlib.import_module(mod); line(OK, f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            line(FAIL if critical else WARN, f"{mod} not importable ({type(e).__name__}) -> pip install {pipname}" + ("" if critical else "  (optional)"))
    try:
        import torch
        line(OK, f"device: {config.DEVICE} (CUDA available: {torch.cuda.is_available()})")
    except Exception: pass
    try:
        import cv2
        from deeplens import preprocessing as pp
        line(OK if not pp._cascade().empty() else FAIL, "face-detector cascade loads")
    except Exception as e: line(FAIL, f"face detector: {e}")
    missing_fe = False
    for f in ["index.html", "about.html", "detector.html", "technology.html", "dashboard.html", "model-performance.html", "dataset.html", "experiments.html",
              "audio-detector.html", "faq.html", "documentation.html", "contact.html", "privacy-policy.html", "terms.html", "404.html",
              "vendor/chart.umd.min.js", "vendor/bootstrap.min.css", "css/style.css", "js/main.js", "js/api.js"]:
        if not (config.FRONTEND_DIR / f).exists(): line(FAIL, f"frontend/{f} missing"); missing_fe = True
    if not missing_fe: line(OK, "frontend files present")
    if config.BEST_CKPT.exists(): line(OK, "trained checkpoint: models/best_model.pt")
    else: line(WARN, "no trained model (models/best_model.pt) - the detector will show 'Model not ready'. Train: python scripts/prepare_dataset.py ; python scripts/tune.py")
    from backend.services import dataset_service, mlflow_service
    ml = mlflow_service.status(); line(OK if ml["run_count"] else WARN, f"MLflow: {ml['message']} ({ml['run_count']} run(s))")
    d = dataset_service.inspect(deep=a.deep, use_cache=False)
    print(f"\nDataset: {d['state'].upper()}  (REAL {d['totals']['real']}, FAKE {d['totals']['fake']}, kind {d['data_kind']})")
    for c in d["checks"]: line({"ok": OK, "warn": WARN, "fail": WARN}[c["status"]], f"{c['name']}: {c['detail']}")
    if d["state"] != "ready":
        print("\nTo prepare the dataset:"); [print("   " + s) for s in d["how_to_prepare"]]
    if a.deep:
        for f in dataset_service.write_metadata(d): print("wrote", f)
    print("\n" + ("Ready: python run.py" if not problems else f"{problems} critical problem(s) found — fix the [FAIL] items above."))
    sys.exit(1 if problems else 0)

if __name__ == "__main__":
    main()
