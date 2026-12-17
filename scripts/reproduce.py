"""Rebuild every table and figure from the files in the repository (no raw data needed).

  python scripts/reproduce.py            features (if missing) + all experiments
  python scripts/reproduce.py --force    recompute the features too

Everything uses fixed seeds (src/config.py). On a laptop CPU this takes about 15-25 minutes.
The full pipeline from the raw photos is in the README ("Rebuild from the raw data").
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script):
    print(f"\n=== {script}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)


if __name__ == "__main__":
    if "--force" in sys.argv or not (ROOT / "data" / "features" / "fruit.npz").exists():
        run("extract_features.py")
    run("run_experiments.py")
