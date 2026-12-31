"""Run the 3 baseline experiments (resnet18 / mobilenet_v3_small / efficientnet_b0) - same as: python scripts/tune.py --preset"""
import subprocess, sys
from pathlib import Path
sys.exit(subprocess.call([sys.executable, str(Path(__file__).with_name("tune.py")), "--preset", *sys.argv[1:]]))
