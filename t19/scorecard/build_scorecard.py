"""Join T19 run evidence and export the final structural scorecard."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import sys

T19 = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(T19.parent))

from t19.h4_budget_tradeoff.h4_analysis import DEFAULT_CONFIG, budget_label, load_config, load_runs, sha256, write_csv


def key(row):
    seed = int(row["seed"]) if str(row["seed"]) not in {"", "none", "None"} else ""
    budget = row.get("max_rules", row.get("budget"))
    return row["stream"], row["variant"], seed, "unbounded" if budget in {"", "inf", None} else str(budget)


def index_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    index = {key(r): r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate run in {path}")
    return index


def combine(measurements, structure, activation, config_path):
    config = load_config(config_path)
    config_hash = sha256(config_path)
    validated, _ = load_runs(measurements, config, config_hash)
    measured = index_csv(measurements)  # Keep the cap-five NO_W rows for the scorecard.
    if {key(r) for r in validated} != {k for k in measured if k[1] == "FULL"}:
        raise ValueError("FULL rows failed H4 input validation")
    baselines = index_csv(structure)
    dominance = index_csv(activation)
    seeds = config["streams"]["agrawal"]["main_seeds"]
    budgets = [budget_label(b) for b in config["h4"]["budgets"]]
    ref = budget_label(config["model"]["max_rules_reference"])
    keys = [(stream, variant, seed, budget)
            for stream, stream_seeds in (("agrawal", seeds), ("elec2", [""]))
            for variant, caps in (("FULL", budgets), ("NO_W", [ref]))
            for budget in caps for seed in stream_seeds]
    if set(keys) != measured.keys() or measured.keys() != baselines.keys() or measured.keys() != dominance.keys():
        raise ValueError("The replay, structural and activation tables must cover the same protocol runs")
    rows = []
    for k in keys:
        m, s, a = measured[k], baselines[k], dominance[k]
        n = int(m["n_scored"])
        if (n != int(a["n_scored"]) or float(m["macro_f1"]) != float(s["macro_f1"])
                or int(m["retained_rules_final"]) != int(s["n_rules_final"])
                or float(m["churn_per_1000"]) != float(s["churn_per_1000"])
                or int(m["n_complete_blocks"]) != int(s["n_full_blocks"])):
            raise ValueError(f"Published and replayed metrics disagree for {k}")
        rows.append(dict(
            stream=k[0], variant=k[1], seed=k[2], max_rules=k[3], n_scored=n,
            accuracy=float(s["acc"]), macro_f1=float(s["macro_f1"]),
            retained_rules_final=int(s["n_rules_final"]), churn_per_1000=float(s["churn_per_1000"]),
            immediate_discard_per_1000=1000 * int(s["n_create_discarded"]) / n,
            retained_creation_per_1000=1000 * int(s["n_create_retained"]) / n,
            retained_removal_per_1000=1000 * (int(s["n_evict_prior"]) + int(s["n_merge_removal"])) / n,
            checkpoint_survival=float(s["checkpoint_survival_mean"]),
            redundant_pair_share=float(m["mean_redundant_pair_share"]) if m["mean_redundant_pair_share"] else None,
            n_redundancy_blocks=int(m["n_redundancy_blocks"]), n_complete_blocks=int(m["n_complete_blocks"]),
            median_relative_dominance=float(a["dominance_median"]),
            max_top_normalized_activation=float(a["top_act_max"]), n_strong=int(a["n_strong"]),
        ))
    return rows


def group_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["stream"], r["variant"], r["max_rules"])].append(r)
    grouped = []
    mean_fields = ("accuracy", "macro_f1", "retained_rules_final", "churn_per_1000",
                   "immediate_discard_per_1000", "retained_creation_per_1000", "retained_removal_per_1000",
                   "checkpoint_survival", "redundant_pair_share")
    for (stream, variant, cap), group in groups.items():
        row = dict(stream=stream, variant=variant, max_rules=cap, n_runs=len(group))
        for field in mean_fields:
            values = [r[field] for r in group]
            if field == "redundant_pair_share" and any(r["n_redundancy_blocks"] != r["n_complete_blocks"] for r in group):
                values = []
            row[field] = mean(values) if values and all(v is not None for v in values) else None
            row[f"{field}_sd"] = stdev(values) if len(values) > 1 and row[field] is not None else None
        row.update(
            median_relative_dominance=median(r["median_relative_dominance"] for r in group),
            max_top_normalized_activation=max(r["max_top_normalized_activation"] for r in group),
            n_strong=sum(r["n_strong"] for r in group),
            n_redundancy_blocks=sum(r["n_redundancy_blocks"] for r in group),
            n_complete_blocks=sum(r["n_complete_blocks"] for r in group),
        )
        grouped.append(row)
    return grouped


HEADERS = ("Stream", "Variant", "Limit", "Macro-F1", "Final rules", "Churn", "Immediate discards",
           "Retained removals", "Survival", "Redundancy (%)", "Top to uniform")
NOTE = ("Agrawal uses five seeds and Elec2 is one descriptive replay. Macro-F1 is mean and sample SD "
        "where applicable. Churn, immediate discards and retained removals are per 1,000 scored observations. "
        "An immediate discard counts once in the discard column and twice in churn. Survival is mean checkpoint "
        "survival. Redundancy is the mean block share of assessable pairs flagged as redundant. Top to uniform is "
        "the median of run-level medians of the top activation divided by the uniform reference.")

INDICATOR_GUIDE = """# Reading the T19 structural scorecard

Use this guide with the [scorecard values](scorecard.md). The structural indicators describe
model behaviour on the evaluated streams. They do not measure human understanding.

FULL and NO_W see the same ordered labelled observations at the five-rule limit.
Safe uses distances, geometric similarity and support to decide when rules are
created, evicted or merged. The stored feature weights affect activation and class
histogram updates. The paired variants therefore have the same rule IDs and structural
event sequence by design. Predictive scores, redundancy and activation dominance
can differ between the variants. Redundancy is classified using both activation
correlation and class-histogram distance. The classification can stay the same
when both values stay on their original sides of the respective thresholds.

| Indicator | What it measures | What it adds beyond rule count | Use |
|---|---|---|---|
| Final rules | Retained rules at the end of the run | Reference measure of the size of the rule base | H1, H4 |
| Churn | Rule creations plus removals per 1,000 scored observations | Detects structural activity at a constant rule count. An immediate discard contributes two events. | H1, H4 |
| Immediate discards | New rules removed in their creation step per 1,000 observations | Identifies creation attempts that leave the retained rule set unchanged. | H1 |
| Retained creations | New rules that survive the creation call per 1,000 observations | Identifies rules that joined the retained set. Any later merge is recorded separately. Available in the CSV. | H1 |
| Retained removals | Evictions and merge removals per 1,000 observations | Identifies rules lost from the retained set. The logger links an eviction to the new rule that replaced it. | H1 |
| Survival | Mean fraction of rules present at a checkpoint that are still present at the next | Shows whether the same rule IDs persist. Survival can be high while the rule base grows. | H1 |
| Redundancy (%) | Mean block share of assessable pairs flagged by activation correlation and class-histogram similarity | Estimates potential overlap among rules. The H2 exclusion test separately measures whether the overlap corresponds to a smaller predictive contribution. | H2, H4 |
| Top to uniform | Top normalized activation divided by the equal-share reference for the same number of rules, summarised by medians | Shows how concentrated the activations are relative to the rule count. A ratio near one indicates nearly equal activations. | Exploratory H3 |
| Strong-event count and maximum top activation | Number of recorded strong events and largest top normalized activation. Available in the CSV. | Shows how often the fixed strong-activation criterion yields observations for H3. Eligibility also depends on the counts in each correctness group. | H3 |
| Accuracy | Share of correct predictions. Available in the CSV. | Quantifies predictive performance for comparison with the majority-class reference. | Predictive context |
| Macro-F1 | Mean of the two class F1 scores | Gives both classes equal weight when comparing predictive performance across budgets. | H4 |
"""


def display_cells(row):
    def fmt(field, digits):
        value = row[field]
        return f"{value:.{digits}f}" if value is not None else "NA"

    f1 = fmt("macro_f1", 3)
    if row["macro_f1_sd"] is not None:
        f1 += f" ± {row['macro_f1_sd']:.3f}"
    n_rules = row["retained_rules_final"]
    share = row["redundant_pair_share"]
    return ["Agrawal" if row["stream"] == "agrawal" else "Elec2", row["variant"],
            row["max_rules"],
            f1, f"{n_rules:.1f}" if n_rules % 1 else f"{n_rules:.0f}",
            fmt("churn_per_1000", 1), fmt("immediate_discard_per_1000", 1),
            fmt("retained_removal_per_1000", 1), fmt("checkpoint_survival", 3),
            f"{100 * share:.2f}" if share is not None else "NA", fmt("median_relative_dominance", 3)]


def render_tables(output, groups):
    cells = [display_cells(row) for row in groups]
    md = ["# T19 structural scorecard", "", "| " + " | ".join(HEADERS) + " |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    md += ["| " + " | ".join(row) + " |" for row in cells]
    md += ["", NOTE, "", "[What each indicator measures](scorecard_indicators.md)", ""]
    (output / "scorecard.md").write_text("\n".join(md), encoding="utf-8")
    (output / "scorecard_indicators.md").write_text(INDICATOR_GUIDE, encoding="utf-8")

    def tex_cell(value):
        if "±" in value:
            return "$" + value.replace(" ± ", r" \pm ") + "$"
        if value in ("FULL", "NO_W"):
            return r"\texttt{" + value.replace("_", r"\_") + "}"
        return value.replace("_", r"\_")

    heads = ("Stream", "Variant", "Limit", "Macro-F1", r"\shortstack{Final\\rules}", "Churn",
             r"\shortstack{Immediate\\discards}", r"\shortstack{Retained\\removals}", "Survival",
             r"\shortstack{Redundancy\\(\%)}", r"\shortstack{Top to\\uniform}")
    tex = [r"\begin{table*}[t]", r"\centering", r"\caption{Predictive and structural results by rule budget.}",
           r"\label{tab:t19-scorecard}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{llrrrrrrrrr}", r"\toprule", " & ".join(heads) + r" \\", r"\midrule"]
    for i, row in enumerate(cells):
        if i and row[0] != cells[i - 1][0]:
            tex.append(r"\midrule")
        tex.append(" & ".join(map(tex_cell, row)) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"\parbox{0.95\textwidth}{" + NOTE + "}",
            r"\end{table*}", ""]
    (output / "scorecard.tex").write_text("\n".join(tex), encoding="utf-8")


def plot_activity(output, rows, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.3), sharex="col", sharey="row", layout="constrained")
    for column, (stream, title) in enumerate((("agrawal", "Agrawal (5 seeds)"), ("elec2", "Elec2 (one replay)"))):
        caps = [r for r in groups if r["stream"] == stream and r["variant"] == "FULL"]
        steps = list(range(len(caps)))
        runs = [r for r in rows if r["stream"] == stream and r["variant"] == "FULL"]
        by_seed = defaultdict(list)
        for r in runs:
            by_seed[r["seed"]].append(r["macro_f1"])
        top, bottom = axes[:, column]
        if len(by_seed) > 1:
            for f1 in by_seed.values():
                top.plot(steps, f1, color="#a1a8ae", lw=0.8, alpha=0.8)
        top.plot(steps, [r["macro_f1"] for r in caps], "o-", color="#1c5476", lw=1.5, ms=4)
        top.set_title(title, fontsize=11)
        discard_events = [2 * r["immediate_discard_per_1000"] for r in caps]
        retained_events = [r["retained_creation_per_1000"] + r["retained_removal_per_1000"] for r in caps]
        bottom.bar(steps, discard_events, width=0.64, color="#8299ab", label="Immediate create/discard events")
        bottom.bar(steps, retained_events, bottom=discard_events, width=0.64, color="#a3482a",
                   label="Retained rule creations/removals")
        bottom.set(xticks=steps, xticklabels=["No cap" if r["max_rules"] == "unbounded" else r["max_rules"]
                                              for r in caps], xlabel="Rule budget")
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylabel("Events per 1,000 observations")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"activity_by_budget.{suffix}", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--structure", type=Path, default=T19 / "scorecard/output/runs.csv")
    parser.add_argument("--activation", type=Path, default=T19 / "h3_purity_reliability/output/h3_dominance_per_run.csv")
    args = parser.parse_args()
    rows = combine(args.measurements, args.structure, args.activation, args.config)
    groups = group_rows(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "scorecard_per_run.csv", rows)
    write_csv(args.output / "scorecard.csv", groups)
    render_tables(args.output, groups)
    plot_activity(args.output, rows, groups)
    inputs = {field: sha256(getattr(args, field)) for field in ("measurements", "structure", "activation", "config")}
    (args.output / "scorecard_inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    print(f"Scorecard: {len(rows)} runs, {len(groups)} groups -> {args.output}")


if __name__ == "__main__":
    main()
