"""End-to-end SMOKE TEST in an isolated workspace (smoke_workspace/): synthetic data -> prepare -> 3 tuning runs -> final eval.
Never touches your real data/, models/ or MLflow store (DEEPLENS_HOME is redirected). Results are meaningless by design."""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; WS = ROOT / "smoke_workspace"; WS.mkdir(exist_ok=True)
env = {**os.environ, "DEEPLENS_HOME": str(WS)}
for cmd in (["make_smoke_data.py"], ["prepare_dataset.py"], ["tune.py", "--trials", "3", "--epochs", "2", "--img-size", "64", "--no-pretrained", "--archs", "mobilenet_v3_small", "resnet18"]):
    print("\n$ python scripts/" + " ".join(cmd)); r = subprocess.call([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]], env=env)
    if r: sys.exit(r)
print("\nSmoke workspace ready. To view it in the website:\n  $env:DEEPLENS_HOME = \"" + str(WS) + "\"; python run.py")
