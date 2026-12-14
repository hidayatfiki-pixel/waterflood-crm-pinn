"""Run the benchmark from extracted synthetic CSV data, not CMG SR3 files."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--frozen-crm", action="store_true", help="Use the archived CRM parameters and predictions rather than recalibrating.")
parser.add_argument("--archived-weights", action="store_true", help="Evaluate archived PINN weights instead of training. Requires --frozen-crm.")
args = parser.parse_args()
if args.archived_weights and not args.frozen_crm:
    parser.error("--archived-weights requires --frozen-crm")
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
def run(name, *extra):
    subprocess.run([sys.executable, str(ROOT / "src" / name), *extra], cwd=ROOT, env=env, check=True)

run("validate_data.py")
if args.frozen_crm:
    shutil.copytree(ROOT / "reference/crm_results", ROOT / "crm_results", dirs_exist_ok=True)
else:
    run("crm_calibration.py")
run("residual_analysis.py")
run("run_pinn.py", *(["--archived-weights"] if args.archived_weights else []))
run("plot_manuscript_results.py")
run("verify_results.py", *(["--archived-weights"] if args.archived_weights else []))
