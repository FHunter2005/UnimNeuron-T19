"""Describe retained-rule state and activation dominance in the reference-budget runs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from t19.h4_budget_tradeoff.h4_analysis import write_csv
from t19.h3_purity_reliability.h3_exploratory import summarise_run
from t19.common.run_protocol import load_config, run_key


def load_checkpoints(path, warmup, n_observations, block_size, budget):
    checkpoints = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            state = checkpoints[int(row["t"])]
            rule_id = int(row["rule_id"])
            if rule_id in state:
                raise ValueError(f"Duplicate rule ID at a checkpoint in {path}")
            state[rule_id] = row

    expected = range(warmup - 1, n_observations, block_size)
    if sorted(checkpoints) != list(expected):
        raise ValueError(f"Missing or unexpected checkpoints in {path}")
    initial = checkpoints[expected[0]]
    if len(initial) != budget or any(state.keys() != initial.keys() for state in checkpoints.values()):
        raise ValueError(f"The reference profiles require stable retained rule IDs in {path}")
    return initial, [checkpoints[t] for t in expected], expected[-1]


def changed_counts(initial, checkpoints, field):
    return sum(any(state[rule_id][field] != row[field] for state in checkpoints)
               for rule_id, row in initial.items())


def describe_run(folder, stream, variant, seed, budget, config, config_hash):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    expected_run = dict(stream=stream, variant=variant, seed=seed, budget=budget, limit=None)
    if manifest["run"] != expected_run or manifest["config_sha256"] != config_hash:
        raise ValueError(f"Run does not match the protocol configuration: {folder}")

    warmup = config["preprocessing"]["warmup"]
    n = config["streams"][stream]["n_observations"]
    block_size = config["evaluation"]["block_size"]
    initial, states, last = load_checkpoints(folder / "checkpoints.csv", warmup, n, block_size, budget)
    dominance = summarise_run(folder / "h3_steps.csv", config["h3"]["strong_activation_min_normalized"])
    if dominance["n_scored"] != n - warmup:
        raise ValueError(f"Incomplete activation history: {folder}")

    key = dict(stream=stream, variant=variant, seed=seed)
    summary = dict(**key, n_rules=budget, first_checkpoint=warmup - 1, last_checkpoint=last,
                   n_checkpoints=len(states), centers_changed=changed_counts(initial, states, "center"),
                   histograms_changed=changed_counts(initial, states, "class_counts"),
                   weights_changed=changed_counts(initial, states, "w"),
                   top_to_uniform=dominance["dominance_median"])
    initial_weights = [tuple(map(float, row["w"].split(";"))) for row in initial.values()]
    final_weights = [tuple(map(float, states[-1][rid]["w"].split(";"))) for rid in initial]
    weights = [dict(**key, feature=feature, warmup_mean=mean(before), warmup_min=min(before),
                    warmup_max=max(before), last_checkpoint_mean=mean(after))
               for feature, before, after in zip(manifest["feature_names"],
                                                 zip(*initial_weights), zip(*final_weights), strict=True)]
    return summary, weights


def render_table(out, summaries, seed_groups):
    rows = {(r["stream"], r["seed"], r["variant"]): r for r in summaries}
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Retained-rule profiles at the five-rule limit. The top-to-uniform ratio is a run median. "
             r"State counts are the number of rules that changed at any complete checkpoint relative to warm-up in \texttt{FULL}.}",
             r"\label{tab:t19-reference-profiles}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Stream/seed & \texttt{FULL} & \texttt{NO\_W} & Centres & Hist. \\", r"\midrule"]
    for stream, seeds in seed_groups:
        for seed in seeds:
            full = rows[stream, seed, "FULL"]
            no_w = rows[stream, seed, "NO_W"]
            name = "Elec2" if stream == "elec2" else f"Agrawal {seed}"
            lines.append(f'{name} & {full["top_to_uniform"]:.3f} & {no_w["top_to_uniform"]:.3f} & '
                         f'{full["centers_changed"]} & {full["histograms_changed"]} ' + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "reference_rule_profiles.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Main phase directory with the reference runs")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    config, config_hash = load_config()
    seed_groups = (("agrawal", config["streams"]["agrawal"]["main_seeds"]), ("elec2", [None]))
    budget = config["model"]["max_rules_reference"]
    summaries, weights = [], []
    for stream, seeds in seed_groups:
        for seed in seeds:
            for variant in config["model"]["variants"]:
                folder = args.results / stream / run_key(variant, budget, seed)
                report, feature_rows = describe_run(folder, stream, variant, seed, budget, config, config_hash)
                summaries.append(report)
                weights.extend(feature_rows)

    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "reference_rule_profiles.csv", summaries)
    write_csv(args.out / "reference_feature_weights.csv", weights)
    render_table(args.out, summaries, seed_groups)
    print(f"Reference profiles for {len(summaries)} runs written to {args.out}")


if __name__ == "__main__":
    main()
