"""Per-run H2 summaries and exact sign-permutation signed-rank analysis.

No observation or block is treated as an independent experimental repetition.
The H2 primary exclusion outcome is L1; metric changes are secondary descriptive
outcomes. NO_W and all Elec2 results remain descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


def exact_signed_rank_less(effects):
    """Exact one-sided signed-rank test of paired effects below zero.

    Drop exact zeros (Wilcox convention), average tied absolute ranks, enumerate
    all 2**m signs. Unlike a no-ties tabulation, this also handles ties exactly
    conditional on observed magnitudes. No random resampling is involved.
    """
    values = np.asarray(effects, dtype=float)
    if not np.isfinite(values).all() or values.ndim != 1:
        raise ValueError("Effects must be a finite one-dimensional vector")
    nonzero = values[values != 0.0]
    n = len(nonzero)
    if n > 20:
        raise ValueError("Exact enumeration is intended for at most 20 seeds")
    if n == 0:
        return dict(status="no_nonzero_effects", n_effective=0, n_zeros=len(values),
                    statistic=0.0, p_value=1.0, minimum_possible_p=1.0)
    absolute = np.abs(nonzero)
    order = np.argsort(absolute, kind="stable")
    # Twice the average ranks are integers even for ties.
    rank2 = np.empty(n, dtype=int)
    i = 0
    while i < n:
        j = i + 1
        while j < n and absolute[order[j]] == absolute[order[i]]:
            j += 1
        rank2[order[i:j]] = (i + 1) + j
        i = j
    observed = int(rank2[nonzero > 0].sum())
    extreme = sum(sum(rank * sign for rank, sign in zip(rank2, signs)) <= observed
                  for signs in product((0, 1), repeat=n))
    return dict(status="ok", n_effective=n, n_zeros=len(values) - n,
                statistic=observed / 2, p_value=extreme / (2 ** n), minimum_possible_p=1 / (2 ** n))


def analyze_runs(root, config, detailed=False):
    """Only manifests below root are considered; pilots/reduced runs are excluded."""
    root = Path(root)
    runs = []
    for p in sorted(root.rglob("run_summary.json")):
        row = json.loads(p.read_text(encoding="utf-8"))
        row["run_directory"] = p.parent.relative_to(root).as_posix()
        runs.append(row)
    expected = config["streams"]["agrawal"]["main_seeds"]
    reference = config["model"]["reference_variant"]
    tests = []
    for variant in config["model"]["variants"]:
        selected = [r for r in runs if r["mode"] == "main" and not r["reduced"]
                    and r["stream"] == "agrawal" and r["variant"] == variant
                    and r["budget"] == config["model"]["max_rules_reference"]]
        grouped = {s: [r for r in selected if r["seed"] == s] for s in expected}
        missing = [s for s, rs in grouped.items() if len(rs) == 0]
        duplicates = [s for s, rs in grouped.items() if len(rs) > 1]
        insufficient = [s for s, rs in grouped.items() if len(rs) == 1 and rs[0]["h2"]["l1_effect"] is None]
        variants_config = {r["config_sha256"] for r in selected}
        code_versions = {r["code_sha256"] for r in selected}
        effects = [{"seed": s, "effect": rs[0]["h2"]["l1_effect"]} for s, rs in grouped.items() if len(rs) == 1]
        result = dict(variant=variant, primary_outcome="l1_effect", alternative="less",
                      budget=config["model"]["max_rules_reference"],
                      expected_seeds=expected, per_seed=effects, missing_seeds=missing,
                      duplicate_seeds=duplicates, insufficient_seeds=insufficient,
                      alpha=config["h2"]["test"]["alpha"], h2_supported=None, p_value=None)
        if missing or duplicates:
            result["status"] = "incomplete_or_duplicate_seed_set"
        elif len(variants_config) != 1 or len(code_versions) != 1:
            result["status"] = "incompatible_configuration_or_code"
        elif insufficient:
            result["status"] = "insufficient_contrast"
        elif variant != reference:
            result["status"] = "exploratory_descriptive_only"
            result["mean_effect"] = float(np.mean([e["effect"] for e in effects]))
        else:
            test = exact_signed_rank_less([e["effect"] for e in effects])
            result.update(test)
            result["mean_effect"] = float(np.mean([e["effect"] for e in effects]))
            result["h2_supported"] = bool(test["p_value"] < result["alpha"])
        tests.append(result)
    summary = dict(primary_outcome="mean_l1_change_target_minus_control",
                   unit_of_replication="agrawal_seed", tests=tests,
                   note="Pilot/reduced runs excluded. NO_W and Elec2 descriptive. No missing effect is replaced by zero.")
    root.mkdir(parents=True, exist_ok=True)
    if detailed:
        (root / "h2_seed_tests.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    fields = ["stream", "variant", "mode", "seed", "budget", "reduced", "accuracy", "macro_f1",
              "h2_status", "n_redundant_pairs", "n_eligible_comparisons", "target_l1", "control_l1", "l1_effect",
              "disagreement_effect", "accuracy_effect", "macro_f1_effect"]
    table = []
    for r in runs:
        h2 = r["h2"]
        table.append(dict(
            **{k: r[k] for k in ("stream", "variant", "mode", "seed", "budget", "reduced")},
            **r["predictive"], h2_status=h2["status"], n_redundant_pairs=h2["counts"].get("redundant_pairs", 0),
            **{k: h2[k] for k in ("n_eligible_comparisons", "target_l1", "control_l1", "l1_effect",
                                  "disagreement_effect", "accuracy_effect", "macro_f1_effect")}))
    with (root / "h2_run_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    def fmt(value):
        return "unavailable" if value is None else f"{value:.6g}"

    lines = ["# H2 results", "", "These results were produced by the H2 runner. Pilot and reduced runs are diagnostic only.", "",
             "Budgets are shown separately. The planned seed test uses only the configured reference budget; other budgets are descriptive here.", "",
             "| Stream | Variant | Mode | Seed | Budget | Accuracy | Macro-F1 | Redundant pairs across blocks | Eligible comparisons | Target L1 | Control L1 | L1 effect |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        budget = "unbounded" if r["budget"] is None else str(r["budget"])
        lines.append(f'| {r["stream"]} | {r["variant"]} | {r["mode"]} | {r["seed"]} | {budget} | {r["accuracy"]:.4f} | '
                     f'{r["macro_f1"]:.4f} | {r["n_redundant_pairs"]} | {r["n_eligible_comparisons"]} | '
                     f'{fmt(r["target_l1"])} | {fmt(r["control_l1"])} | {fmt(r["l1_effect"])} |')
    lines += ["", "Target L1 and control L1 give the mean score changes for the two exclusions. Each eligible "
              "target–block comparison receives equal weight. The L1 effect is target L1 minus control L1. "
              "Negative effects favour H2. Accuracy and Macro-F1 effects are signed changes.", ""]
    for t in tests:
        lines.append(f'- {t["variant"]}, reference budget {t["budget"]}: {t["status"]}; p={t["p_value"]}; H2 supported={t["h2_supported"]}.')
        effects = ", ".join(f'seed {e["seed"]}: {e["effect"]}' for e in t["per_seed"])
        lines.append(f'  Seed effects: {effects or "no main runs"}.')
        lines.append(f'  Missing seeds: {t["missing_seeds"]}; insufficient contrast: {t["insufficient_seeds"]}; '
                     f'duplicates: {t["duplicate_seeds"]}; significance level: {t["alpha"]}.')
    lines += ["", "## Exploratory activation and eligibility diagnostics", "",
              "These diagnostics do not change H2 selection thresholds or establish H2 support. "
              "Only complete scored blocks contribute. Activations are measured before learning; "
              "future information is not used to construct current inputs or selections.", "",
              "R is the actual rule count at prediction time, not the configured budget. "
              "Normalized contributions sum to one: their uniform baseline is 1/R. "
              "A lower normalized contribution alone does not demonstrate weaker raw activation. "
              "Concentration is the sum of squared normalized contributions (uniform: 1/R; single contributor: 1).", "",
              "Pair counts are pair–block occurrences. A pair can supply two targets, and observations may recur "
              "across comparisons. Discovery counts include the last complete block, whose selections may have "
              "no following evaluation block. Partial evaluation blocks are reported separately and excluded "
              "from H2 effects.", ""]
    for r in runs:
        budget = "unbounded" if r["budget"] is None else str(r["budget"])
        lines += [f'### {r["stream"]} / {r["variant"]} / {r["mode"]} / seed {r["seed"]} / budget {budget}', "",
                  f'[Run summary]({r["run_directory"]}/run_summary.json)', ""]
        diagnostic = r["h2"].get("exploratory")
        if diagnostic is None:
            lines += ["Activation and eligibility diagnostics were not recorded by this older run. "
                      "They cannot be reconstructed from its summary alone.", ""]
            continue
        lines += ["| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for a in diagnostic["activation_by_rule_count"]:
            lines.append(f'| {a["n_rules"]} | {a["n_observations"]} | {a["n_normalized"]} | '
                         + " | ".join(fmt(a[k]) for k in (
                             "mean_raw_activation", "mean_max_raw_activation", "mean_max_normalized_contribution",
                             "mean_normalized_concentration", "uniform_contribution")) + " |")
        lines += ["", "| Eligibility stage or exclusion reason | Count |", "|---|---:|"]
        for key, count in diagnostic["eligibility"].items():
            lines.append(f'| {key.replace("_", " ")} | {count} |')
        lines.append("")
    (root / "H2_RESULTS.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "protocol_config.json"))
    parser.add_argument("--detailed", action="store_true", help="Also save the statistical-test JSON")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    print(json.dumps(analyze_runs(args.results, config, detailed=args.detailed), indent=2))


if __name__ == "__main__":
    main()
