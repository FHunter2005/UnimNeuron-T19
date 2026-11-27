"""Compare H4 rule budgets using run summaries, without running or changing a model.

The analysis core uses only the Python standard library. Matplotlib is imported
only when plots are requested. See H4_README.md for the proposed runner contract.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "t19" / "protocol_config.json"
FIELDS = (
    "data_kind", "protocol_sha256", "stream", "seed", "variant", "max_rules",
    "n_scored", "macro_f1", "retained_rules_final", "mean_redundant_pair_share",
    "n_complete_blocks", "n_redundancy_blocks", "churn_per_1000",
)
FIXTURE_KIND = "synthetic_fixture"


class InputError(ValueError):
    """An input cannot be interpreted under the supplied protocol."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budget_label(value: int | None) -> str:
    return "unbounded" if value is None else str(value)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    h4 = config["h4"]
    budgets = h4["budgets"]
    if len(budgets) < 2 or len(set(budgets)) != len(budgets):
        raise InputError("H4 needs at least two distinct budgets in comparison order.")
    if any(b is not None and (type(b) is not int or b < 1) for b in budgets):
        raise InputError("Budgets must be positive integers or JSON null (unbounded).")
    seeds = config["streams"]["agrawal"]["main_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise InputError("Agrawal main_seeds must be distinct integers.")
    if config["streams"]["agrawal"]["pilot_seed"] in seeds:
        raise InputError("The pilot seed must not be a main seed.")
    if not 1 <= h4["min_seeds_below_margin"] <= len(seeds):
        raise InputError("min_seeds_below_margin exceeds the available main seeds.")
    for name in ("macro_f1_margin", "redundancy_increase_abs"):
        if not 0 < h4[name] <= 1:
            raise InputError(f"Invalid H4 threshold: {name}.")
    for name in ("churn_increase_rel", "churn_increase_abs_per_1000"):
        if not math.isfinite(h4[name]) or h4[name] < 0:
            raise InputError(f"Invalid H4 threshold: {name}.")
    if config["evaluation"]["block_size"] < 1:
        raise InputError("block_size must be positive.")
    for stream in ("agrawal", "elec2"):
        if config["streams"][stream]["n_observations"] <= config["preprocessing"]["warmup"]:
            raise InputError(f"No scored observations configured for {stream}.")
    return config


def number(value: str, name: str, *, integer: bool = False,
           minimum: float = 0, maximum: float = math.inf) -> float | int:
    try:
        parsed = int(value) if integer else float(value)
    except (ValueError, TypeError) as exc:
        raise InputError(f"{name} must be {'an integer' if integer else 'numeric'}.") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise InputError(f"{name} must be finite and in [{minimum}, {maximum}].")
    return parsed


def load_runs(path: Path, config: dict, config_hash: str,
              allow_fixture: bool = False) -> tuple[list[dict], dict]:
    runs, seen, kinds = [], set(), set()
    ignored_no_w = 0
    budgets = {budget_label(b) for b in config["h4"]["budgets"]}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not set(FIELDS).issubset(headers):
            raise InputError(f"CSV needs unique headers including: {', '.join(FIELDS)}")
        for line, raw in enumerate(reader, 2):
            try:
                if None in raw or any(value is None for value in raw.values()):
                    raise InputError("The row has a different number of cells from the header.")
                row = {key: value.strip() for key, value in raw.items()}
                if row["data_kind"] not in {"experimental", FIXTURE_KIND}:
                    raise InputError("data_kind must be experimental or synthetic_fixture.")
                kinds.add(row["data_kind"])
                if row["protocol_sha256"] != config_hash:
                    raise InputError("protocol_sha256 does not match the supplied config file.")
                stream, seed = row["stream"], row["seed"]
                if stream not in {"agrawal", "elec2"}:
                    raise InputError("stream must be agrawal or elec2.")
                if stream == "agrawal":
                    seed = number(seed, "seed", integer=True)
                    if seed not in config["streams"]["agrawal"]["main_seeds"]:
                        raise InputError("Only configured main seeds are accepted; exclude pilot runs.")
                elif seed != "":
                    raise InputError("Elec2 uses a blank seed cell for its single chronological replay.")
                if row["variant"] not in {"FULL", "NO_W"}:
                    raise InputError("variant must be FULL or NO_W.")
                budget = row["max_rules"]
                if budget not in budgets:
                    raise InputError("max_rules must be a configured budget; spell the uncapped case unbounded.")
                expected_scored = config["streams"][stream]["n_observations"] - config["preprocessing"]["warmup"]
                scored = number(row["n_scored"], "n_scored", integer=True, minimum=1)
                if scored != expected_scored:
                    raise InputError(f"n_scored must be {expected_scored} for {stream}.")
                complete_blocks = expected_scored // config["evaluation"]["block_size"]
                n_blocks = number(row["n_complete_blocks"], "n_complete_blocks", integer=True)
                if n_blocks != complete_blocks:
                    raise InputError(f"n_complete_blocks must be {complete_blocks} for {stream}.")
                n_redundancy = number(row["n_redundancy_blocks"], "n_redundancy_blocks",
                                      integer=True, maximum=n_blocks)
                if not row["mean_redundant_pair_share"]:
                    if n_redundancy != 0:
                        raise InputError("A missing redundancy mean requires n_redundancy_blocks=0.")
                    redundancy = None
                else:
                    redundancy = number(row["mean_redundant_pair_share"],
                                        "mean_redundant_pair_share", maximum=1)
                    if n_redundancy == 0:
                        raise InputError("A redundancy mean requires at least one measured block.")
                run = {
                    "data_kind": row["data_kind"], "protocol_sha256": config_hash,
                    "stream": stream, "seed": seed, "variant": row["variant"],
                    "max_rules": budget, "n_scored": scored,
                    "macro_f1": number(row["macro_f1"], "macro_f1", maximum=1),
                    "retained_rules_final": number(row["retained_rules_final"],
                        "retained_rules_final", integer=True, minimum=1,
                        maximum=math.inf if budget == "unbounded" else int(budget)),
                    "mean_redundant_pair_share": redundancy,
                    "n_complete_blocks": n_blocks, "n_redundancy_blocks": n_redundancy,
                    "churn_per_1000": number(row["churn_per_1000"], "churn_per_1000"),
                }
                key = stream, seed, run["variant"], budget
                if key in seen:
                    raise InputError(f"Duplicate run key: {key}.")
                seen.add(key)
                if run["variant"] == "NO_W":
                    ignored_no_w += 1
                else:
                    runs.append(run)
            except InputError as exc:
                raise InputError(f"CSV line {line}: {exc}") from exc
    if len(kinds) != 1:
        raise InputError("The CSV must contain one data_kind; do not mix fixtures and experiments.")
    if FIXTURE_KIND in kinds and not allow_fixture:
        raise InputError("Synthetic fixtures require --allow-fixture and are not research evidence.")
    if not runs:
        raise InputError("No FULL runs to analyze.")
    order = {budget_label(b): i for i, b in enumerate(config["h4"]["budgets"])}
    runs.sort(key=lambda r: (r["stream"], r["seed"] if r["seed"] != "" else -1,
                             order[r["max_rules"]]))
    return runs, {"data_kind": next(iter(kinds)), "ignored_no_w_rows": ignored_no_w}


def mean(values) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def at_least(value: float, threshold: float) -> bool:
    """Treat floating-point round-off at a boundary as equality."""
    return value >= threshold or math.isclose(value, threshold, rel_tol=0, abs_tol=1e-12)


def below(value: float, threshold: float) -> bool:
    return value < threshold and not math.isclose(value, threshold, rel_tol=0, abs_tol=1e-12)


def churn_increased(lower: float, upper: float, h4: dict) -> bool:
    delta = upper - lower
    # Multiplication avoids dividing by zero when baseline churn is zero.
    return (at_least(delta, h4["churn_increase_abs_per_1000"])
            and at_least(delta, lower * h4["churn_increase_rel"]))


def analyze(runs: list[dict], config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Return per-seed effects, adjacent-budget summaries and stream assessments."""
    h4 = config["h4"]
    budgets = [budget_label(b) for b in h4["budgets"]]
    lookup = {(r["stream"], r["seed"], r["max_rules"]): r for r in runs}
    effects, comparisons, assessments = [], [], []
    for stream in ("agrawal", "elec2"):
        seeds = config["streams"]["agrawal"]["main_seeds"] if stream == "agrawal" else [""]
        for lower, upper in zip(budgets, budgets[1:]):
            pairs, n_valid = [], 0
            for seed in seeds:
                left, right = lookup.get((stream, seed, lower)), lookup.get((stream, seed, upper))
                row = {"stream": stream, "seed": seed, "lower_budget": lower,
                       "upper_budget": upper, "status": "complete",
                       "macro_f1_gain": None, "redundancy_change": None,
                       "churn_change_per_1000": None, "gain_below_margin": None}
                if left is None or right is None:
                    row["status"] = ("missing_both" if left is None and right is None
                                     else "missing_lower" if left is None else "missing_upper")
                else:
                    row["macro_f1_gain"] = right["macro_f1"] - left["macro_f1"]
                    row["gain_below_margin"] = below(row["macro_f1_gain"], h4["macro_f1_margin"])
                    row["churn_change_per_1000"] = right["churn_per_1000"] - left["churn_per_1000"]
                    full_coverage = all(r["n_redundancy_blocks"] == r["n_complete_blocks"]
                                        and r["mean_redundant_pair_share"] is not None
                                        for r in (left, right))
                    if full_coverage:
                        row["redundancy_change"] = (right["mean_redundant_pair_share"]
                                                    - left["mean_redundant_pair_share"])
                        n_valid += 1
                    else:
                        row["status"] = "incomplete_redundancy_coverage"
                    pairs.append((left, right, row))
                effects.append(row)
            complete = n_valid == len(seeds)
            gain = mean(p[2]["macro_f1_gain"] for p in pairs)
            redundancy_delta = mean(p[2]["redundancy_change"] for p in pairs
                                    if p[2]["redundancy_change"] is not None)
            lower_churn = mean(p[0]["churn_per_1000"] for p in pairs)
            upper_churn = mean(p[1]["churn_per_1000"] for p in pairs)
            n_below = sum(p[2]["gain_below_margin"] for p in pairs)
            redundancy_up = at_least(redundancy_delta, h4["redundancy_increase_abs"]) if complete else None
            churn_up = churn_increased(lower_churn, upper_churn, h4) if complete else None
            required = h4["min_seeds_below_margin"] if stream == "agrawal" else 1
            meets = (below(gain, h4["macro_f1_margin"]) and n_below >= required
                     and (redundancy_up or churn_up)) if complete else None
            comparisons.append({
                "stream": stream, "lower_budget": lower, "upper_budget": upper,
                "status": "complete" if complete else "incomplete",
                "expected_seed_pairs": len(seeds), "available_seed_pairs": len(pairs),
                "complete_seed_pairs": n_valid, "mean_macro_f1_gain": gain,
                "seeds_below_margin": n_below, "mean_redundancy_change": redundancy_delta,
                "mean_lower_churn": lower_churn, "mean_upper_churn": upper_churn,
                "mean_churn_change_per_1000": upper_churn - lower_churn if pairs else None,
                "redundancy_increased": redundancy_up, "churn_increased": churn_up,
                "practical_condition_met": meets,
            })
        stream_comparisons = [r for r in comparisons if r["stream"] == stream]
        sweep_complete = all(r["status"] == "complete" for r in stream_comparisons)
        assessment = ("incomplete" if not sweep_complete else "descriptive_only" if stream == "elec2"
                      else "supported" if any(r["practical_condition_met"] for r in stream_comparisons)
                      else "not_supported")
        assessments.append({"stream": stream, "sweep_complete": sweep_complete,
                            "practical_assessment": assessment})
    return effects, comparisons, assessments


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def display(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_report(output: Path, metadata: dict, comparisons: list[dict], assessments: list[dict]) -> None:
    fixture = metadata["data_kind"] == FIXTURE_KIND
    lines = ["# H4 budget comparison", "",
             "**DEMONSTRATION ONLY: artificial fixtures, not experimental evidence.**" if fixture
             else "Assessment of the practical criteria in protocol section 9.", "",
             f"Protocol version: `{metadata['protocol_version']}`.",
             f"Config SHA-256: `{metadata['protocol_sha256']}`.", "",
             "A positive gain means the larger budget has higher final cumulative Macro-F1.",
             "A gain below the practical margin includes performance decreases; it is not proof of equivalence.",
             "Means and differences use matched seeds only. Missing runs or redundancy coverage make the assessment incomplete.", "",
             "| Stream | Budgets | Complete pairs | Mean F1 gain | Seeds below margin | Redundancy change | Churn change / 1,000 | Practical condition |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for row in comparisons:
        lines.append("| " + " | ".join(display(v) for v in (
            row["stream"], f"{row['lower_budget']} -> {row['upper_budget']}",
            f"{row['complete_seed_pairs']}/{row['expected_seed_pairs']}", row["mean_macro_f1_gain"],
            row["seeds_below_margin"], row["mean_redundancy_change"],
            row["mean_churn_change_per_1000"], row["practical_condition_met"])) + " |")
    lines += ["", "## Assessments", ""]
    for row in assessments:
        prefix = "Fixture calculation, not a scientific conclusion" if fixture else "Practical assessment"
        lines.append(f"- {row['stream']}: {prefix}: **{row['practical_assessment']}**.")
    lines += ["", "## Scope and unresolved protocol choices", "",
              "- Elec2 is a single chronological replay and is descriptive only.",
              "- No H4 p-values are calculated: section 10 mentions Wilcoxon, but section 9 does not specify its H4 null, endpoint or comparison. The team must resolve this before freezing M6.",
              "- This analyzer consumes upstream metrics; it does not establish logger parity, verify model learning or independently reconstruct the streams.",
              "- Confirm the input contract and the treatment of undefined activation correlations with the H2/runner owners before producing main results.",
              f"- Validated NO_W rows excluded from H4: {metadata['ignored_no_w_rows']}.",
              "- The implementation uses the current config, which may still be a draft; it does not freeze or alter it.", ""]
    (output / "h4_report.md").write_text("\n".join(lines), encoding="utf-8")


def make_plots(output: Path, runs: list[dict], config: dict, fixture: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = [budget_label(b) for b in config["h4"]["budgets"]]
    notice = "ARTIFICIAL DATA - NOT RESEARCH RESULTS" if fixture else "Available runs; Elec2 is descriptive"
    metrics = (("macro_f1", "Final cumulative Macro-F1"),
               ("retained_rules_final", "Final retained rules"),
               ("mean_redundant_pair_share", "Mean redundant-pair share"),
               ("churn_per_1000", "Events per 1,000 scored observations"))
    for stream in ("agrawal", "elec2"):
        selected = [r for r in runs if r["stream"] == stream]
        if not selected:
            continue
        grouped = defaultdict(list)
        for run in selected:
            grouped[run["max_rules"]].append(run)
        labels = [f"{b}\n(n={len(grouped[b])})" for b in budgets]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for ax, (key, title) in zip(axes.flat, metrics):
            for seed in {r["seed"] for r in selected}:
                by_budget = {r["max_rules"]: r for r in selected if r["seed"] == seed}
                values = [by_budget[b][key] if b in by_budget and by_budget[b][key] is not None
                          else math.nan for b in budgets]
                ax.plot(range(len(budgets)), values, color="0.7", linewidth=0.8, alpha=0.6)
            averages = [mean(r[key] for r in grouped[b] if r[key] is not None) for b in budgets]
            ax.plot(range(len(budgets)), [v if v is not None else math.nan for v in averages],
                    "o-", color="#245b85", linewidth=2, label="Mean of available runs")
            ax.set(xticks=range(len(budgets)), xticklabels=labels, xlabel="Rule budget", ylabel=title)
            if key in {"macro_f1", "mean_redundant_pair_share"}:
                ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
        fig.suptitle(f"{stream}: budget scorecard\n{notice}", fontsize=12)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"budget_scorecard_{stream}.{suffix}", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, key, xlabel in zip(axes, ("mean_redundant_pair_share", "churn_per_1000"),
                                   ("Mean redundant-pair share", "Churn per 1,000 scored observations")):
            for index, budget in enumerate(budgets):
                eligible = [r for r in grouped[budget] if r[key] is not None]
                if not eligible:
                    continue
                color = plt.get_cmap("viridis")(index / max(1, len(budgets) - 1))
                ax.scatter([r[key] for r in eligible], [r["macro_f1"] for r in eligible],
                           color=color, alpha=0.35, s=20)
                x, y = mean(r[key] for r in eligible), mean(r["macro_f1"] for r in eligible)
                ax.scatter([x], [y], color=color, edgecolor="black", s=70, label=budget)
                offset = (8 + 12 * index) * (-1 if y > 0.85 else 1)
                ax.annotate(budget, (x, y), xytext=(6, offset), textcoords="offset points",
                            fontsize=8, arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.5})
            ax.set(xlabel=xlabel, ylabel="Final cumulative Macro-F1", ylim=(0, 1))
            if key == "mean_redundant_pair_share":
                ax.set_xlim(0, 1)
            ax.grid(alpha=0.2)
        axes[1].legend(title="Budget", loc="best", fontsize=8)
        fig.suptitle(f"{stream}: predictive / structural trade-offs\n{notice}", fontsize=12)
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"tradeoffs_{stream}.{suffix}", dpi=180)
        plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV with one summary per run.")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--allow-fixture", action="store_true")
    parser.add_argument("--no-plots", action="store_true", help="Use only standard-library dependencies.")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        config_hash = sha256(args.config)
        runs, metadata = load_runs(args.input, config, config_hash, args.allow_fixture)
        effects, comparisons, assessments = analyze(runs, config)
        output = args.output.resolve()
        protected = [ROOT, ROOT / ".git", ROOT / "results_exp", ROOT / "results_exp2",
                     ROOT / "t19" / "results_baseline"]
        if output == ROOT or any(output == p or p in output.parents for p in protected[1:]):
            raise InputError("Choose a separate H4 output folder, not a baseline or Git folder.")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise InputError("Output must be a new or empty directory; existing results are not overwritten.")
        if not args.no_plots:
            try:
                import matplotlib  # noqa: F401
            except ImportError as exc:
                raise InputError("Install the project's matplotlib dependency or use --no-plots.") from exc
        metadata.update({
            "protocol_version": config.get("protocol_version", "unspecified"),
            "protocol_sha256": config_hash, "input_sha256": sha256(args.input),
            "analysis_source_sha256": sha256(Path(__file__)), "analysis_git_commit": git_commit(),
            "analysis_python_version": sys.version,
            "analysis_matplotlib_version": None if args.no_plots else matplotlib.__version__,
            "input": str(args.input.resolve()), "config": str(args.config.resolve()),
            "thresholds": config["h4"], "plots_generated": not args.no_plots,
            "input_is_fixture": metadata["data_kind"] == FIXTURE_KIND,
            "h4_p_values": "not_computed_protocol_underspecified",
        })
        for collection in (effects, comparisons, assessments):
            for row in collection:
                row["data_kind"] = metadata["data_kind"]
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "selected_runs.csv", runs, FIELDS)
        write_csv(output / "paired_effects.csv", effects)
        write_csv(output / "budget_comparisons.csv", comparisons)
        write_report(output, metadata, comparisons, assessments)
        (output / "analysis.json").write_text(json.dumps({"metadata": metadata,
            "assessments": assessments, "comparisons": comparisons}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if not args.no_plots:
            make_plots(output, runs, config, metadata["data_kind"] == FIXTURE_KIND)
        print(f"Analyzed {len(runs)} FULL run summaries -> {output}")
        if metadata["data_kind"] == FIXTURE_KIND:
            print("DEMONSTRATION ONLY: artificial fixtures, not experimental evidence.")
        for assessment in assessments:
            prefix = "Fixture calculation" if metadata["data_kind"] == FIXTURE_KIND else "Practical assessment"
            print(f"{assessment['stream']}: {prefix}: {assessment['practical_assessment']}")
        return 0
    except (InputError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"H4 analysis error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
