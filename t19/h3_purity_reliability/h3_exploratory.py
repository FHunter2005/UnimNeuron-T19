"""
Exploratory H3 analysis (M8 feedback): intensity of the most activated rule
relative to the number of retained rules.

The pre-registered H3 is unchanged (threshold 0.5 kept, PROTOCOL.md section 8).
This only describes how far the top rule's normalized activation is from the
uniform value 1 / n_rules, per run and per rule budget.

    dominance = top_norm_act * n_rules      (1.0 = all rules equally active)

Usage (from the repo root):
    python t19/h3_purity_reliability/h3_exploratory.py --results <results_protocol/main> --out t19/h3_purity_reliability/output
"""
import argparse
import glob
import json
import os
from pathlib import Path
import re

import pandas as pd

RUN_RE = re.compile(r"^(?P<variant>FULL|NO_W)_b(?P<budget>inf|\d+)_s(?P<seed>none|\d+)$")
BUDGET_ORDER = {"3": 0, "5": 1, "10": 2, "20": 3, "inf": 4}


def protocol_threshold():
    config = json.loads((Path(__file__).resolve().parents[1] / "protocol_config.json").read_text(encoding="utf-8"))
    return float(config["h3"]["strong_activation_min_normalized"])


def summarise_run(path, threshold=None):
    if threshold is None:
        threshold = protocol_threshold()
    d = pd.read_csv(path)
    dom = d["top_norm_act"] * d["n_rules"]
    return dict(
        n_scored=len(d),
        n_strong=int(d["strong"].astype(bool).sum()),
        n_above_threshold=int((d["top_norm_act"] >= threshold).sum()),
        n_rules_median=float(d["n_rules"].median()),
        n_rules_max=int(d["n_rules"].max()),
        top_act_median=float(d["top_norm_act"].median()),
        top_act_max=float(d["top_norm_act"].max()),
        uniform_median=float((1.0 / d["n_rules"]).median()),
        dominance_median=float(dom.median()),
        dominance_p95=float(dom.quantile(0.95)),
        dominance_max=float(dom.max()),
        share_dominance_ge_1_1=float((dom >= 1.1).mean()),
    )


def collect(results_dir, threshold=None):
    if threshold is None:
        threshold = protocol_threshold()
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "*", "h3_steps.csv"))):
        run = os.path.basename(os.path.dirname(path))
        stream = os.path.basename(os.path.dirname(os.path.dirname(path)))
        m = RUN_RE.match(run)
        if not m:
            continue
        rows.append(dict(stream=stream, run=run, **m.groupdict(), **summarise_run(path, threshold)))
    if not rows:
        raise SystemExit(f"no h3_steps.csv found under {results_dir}")
    df = pd.DataFrame(rows)
    df["_order"] = df["budget"].map(BUDGET_ORDER)
    return df.sort_values(["stream", "variant", "_order", "seed"]).drop(columns="_order")


def by_budget(per_run):
    g = per_run.groupby(["stream", "variant", "budget"], sort=False)
    return g.agg(n_runs=("run", "size"),
                 n_scored=("n_scored", "sum"),
                 n_strong=("n_strong", "sum"),
                 n_rules_median=("n_rules_median", "median"),
                 top_act_median=("top_act_median", "median"),
                 top_act_max=("top_act_max", "max"),
                 dominance_median=("dominance_median", "median"),
                 dominance_p95=("dominance_p95", "median"),
                 dominance_max=("dominance_max", "max")).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder with <stream>/<run>/h3_steps.csv")
    ap.add_argument("--out", default=str(Path(__file__).with_name("output")))
    ap.add_argument("--threshold", type=float, default=protocol_threshold(),
                    help="Cutoff for n_above_threshold. Recorded strong flags keep their original criteria.")
    args = ap.parse_args(argv)

    per_run = collect(args.results, args.threshold)
    summary = by_budget(per_run)
    os.makedirs(args.out, exist_ok=True)
    per_run.to_csv(os.path.join(args.out, "h3_dominance_per_run.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "h3_dominance_by_budget.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"runs: {len(per_run)} | scored observations: {per_run.n_scored.sum():,} | "
          f"recorded strong events: {per_run.n_strong.sum()} | "
          f"top activation >= {args.threshold:g}: {per_run.n_above_threshold.sum()}")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
