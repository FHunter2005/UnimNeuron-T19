"""
Run the original baseline experiment (exp_sota_comparison.py) WITHOUT editing it.

- Works around the unused import of the missing module `enfs_uni0_evolving`.
- Lets us choose the experiment mode (prelim/complete) from the command line.
- Writes outputs to a separate folder so the reference results in results_exp/ stay untouched.

Usage (from the project root):
    python t19/common/run_baseline.py --mode prelim
    python t19/common/run_baseline.py --mode complete
"""
import argparse
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if __package__ in (None, ""):
    sys.path.insert(0, ROOT)

# The baseline imports a module that is not in the repository and never uses it.
# Register an empty stand-in so the import succeeds without modifying the baseline file.
sys.modules["enfs_uni0_evolving"] = types.SimpleNamespace(ENFSUni0Evolving=None)

import exp_sota_comparison as baseline  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["prelim", "complete"], default="prelim")
args = parser.parse_args()

baseline.EXPERIMENT_MODE = args.mode
baseline.BASE_OUTDIR = os.path.join(ROOT, "t19", "results_baseline", args.mode)
os.makedirs(baseline.BASE_OUTDIR, exist_ok=True)

print(f"Running baseline in mode={args.mode}, outputs -> {baseline.BASE_OUTDIR}")
baseline.main()