"""Write reports/PROJECT_AUDIT.md describing what exists in YOUR copy of the project right now
(features, datasets, models, MLflow, dependencies, configuration). Read-only: nothing is modified or deleted."""
import importlib, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from backend.services import dataset_service, mlflow_service, model_service

def has(m):
    try: importlib.import_module(m); return True
    except Exception: return False

def main():
    d = dataset_service.inspect(deep=False, use_cache=False); ml = mlflow_service.status(); ms = model_service.status()
    ls = lambda p, pat="*": sorted(x.name for x in Path(p).glob(pat)) if Path(p).exists() else []
    L = [f"# DeepLens project audit", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_\n", "## 1. Components"]
    comps = {"Streamlit UI (legacy)": (config.ROOT / "legacy_streamlit").exists() or (config.ROOT / "app.py").exists(), "Flask backend": (config.ROOT / "backend" / "app.py").exists(),
             "HTML/CSS/JS frontend": (config.FRONTEND_DIR / "index.html").exists(), "EfficientNet-B0 model code": (config.ROOT / "deeplens" / "model.py").exists(), "Training (MLflow)": (config.ROOT / "deeplens" / "train.py").exists(),
             "Grad-CAM": (config.ROOT / "deeplens" / "gradcam.py").exists(), "Face detection": (config.ASSETS_DIR / "haarcascade_frontalface_default.xml").exists(), "Video pipeline": (config.ROOT / "deeplens" / "video.py").exists(),
             "Evaluation": (config.ROOT / "deeplens" / "evaluate.py").exists(), "Report generation": (config.ROOT / "deeplens" / "reports.py").exists()}
    L += [f"- {'✅' if v else '❌'} {k}" for k, v in comps.items()]
    L += ["\n## 2. Datasets", f"- State: **{d['state']}** · kind: {d['data_kind']}", f"- REAL images: {d['totals']['real']} · FAKE images: {d['totals']['fake']}"]
    L += [f"- {'✅' if c['status']=='ok' else '⚠️' if c['status']=='warn' else '❌'} {c['name']}: {c['detail']}" for c in d["checks"]]
    L += ["\n## 3. Models", f"- Checkpoint present: {ms['checkpoint_present']} · ready: {ms['ready']} · data kind: {ms.get('data_kind')}", f"- Files in models/: {ls(config.MODELS_DIR) or 'none'}",
          f"- Per-run reports in reports/: {[x.name[:8] for x in config.REPORTS_DIR.iterdir() if x.is_dir() and x.name not in ('generated','evaluation')] if config.REPORTS_DIR.exists() else []}"]
    L += ["\n## 4. MLflow", f"- Installed: {ml['mlflow_installed']} · store: {ml['store_present']} · runs: {ml['run_count']} · {ml['message']}"]
    L += ["\n## 5. Dependencies"] + [f"- {'✅' if has(m) else '❌'} {p}" for m, p in [("torch", "torch"), ("torchvision", "torchvision"), ("cv2", "opencv-python"), ("flask", "flask"), ("mlflow", "mlflow"), ("sklearn", "scikit-learn"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("waitress", "waitress"), ("streamlit", "streamlit (NOT required)")]]
    L += ["\n## 6. Configuration notes", f"- Paths are project-relative (config.py). DEVICE = {config.DEVICE}.", "- opencv-python must be < 5 (or keep the vendored cascade in assets/).", "- Run `python scripts/verify_environment.py --deep` for a full dataset verification."]
    out = config.REPORTS_DIR / "PROJECT_AUDIT.md"; out.parent.mkdir(exist_ok=True); out.write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print("\nsaved", out)

if __name__ == "__main__":
    main()
