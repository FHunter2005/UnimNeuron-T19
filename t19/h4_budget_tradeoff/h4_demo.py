"""Write artificial H4 summaries for exercising the analysis, not model results."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from t19.h4_budget_tradeoff.h4_analysis import DEFAULT_CONFIG, FIELDS, FIXTURE_KIND, budget_label, load_config, sha256, write_csv


def demo_runs(config: dict, config_hash: str) -> list[dict]:
    # Deliberately constructed curves; no learner or dataset is executed here.
    f1 = (0.60, 0.68, 0.685, 0.686, 0.686)
    redundancy = (0.05, 0.10, 0.20, 0.30, 0.40)
    churn = (4.0, 4.0, 4.0, 4.0, 4.0)
    budgets = config["h4"]["budgets"]
    if len(budgets) != len(f1):
        raise ValueError("The demo fixture is designed for the five budgets in the current draft.")
    rows = []
    for stream in ("agrawal", "elec2"):
        seeds = config["streams"]["agrawal"]["main_seeds"] if stream == "agrawal" else [""]
        scored = config["streams"][stream]["n_observations"] - config["preprocessing"]["warmup"]
        blocks = scored // config["evaluation"]["block_size"]
        for seed_index, seed in enumerate(seeds):
            for index, budget in enumerate(budgets):
                rows.append({
                    "data_kind": FIXTURE_KIND, "protocol_sha256": config_hash,
                    "stream": stream, "seed": seed, "variant": "FULL",
                    "max_rules": budget_label(budget), "n_scored": scored,
                    "macro_f1": f1[index] + seed_index * 0.002,
                    "retained_rules_final": budget if budget is not None else 25,
                    "mean_redundant_pair_share": redundancy[index],
                    "n_complete_blocks": blocks, "n_redundancy_blocks": blocks,
                    "churn_per_1000": churn[index],
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file; existing files are not overwritten.")
    rows = demo_runs(load_config(args.config), sha256(args.config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows, FIELDS)
    print(f"Wrote {len(rows)} ARTIFICIAL run summaries -> {args.output}")
    print("No dataset or model was executed. This CSV is not scientific evidence.")


if __name__ == "__main__":
    main()
