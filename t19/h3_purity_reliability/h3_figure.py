"""
Figure for the exploratory H3 analysis: dominance of the most activated rule
(top_norm_act * n_rules) by rule budget, against the dominance a rule would need
to reach the pre-registered strong-activation threshold (0.5 * n_rules).

Reads  t19/h3_purity_reliability/output/h3_dominance_by_budget.csv (from h3_exploratory.py)
Writes t19/h3_purity_reliability/output/h3_dominance_by_budget.{png,pdf}

Usage (from the repo root):
    python t19/h3_purity_reliability/h3_figure.py
"""
import argparse
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from t19.h3_purity_reliability.h3_exploratory import protocol_threshold

BUDGETS = ["3", "5", "10", "20", "inf"]
LABELS = ["3", "5", "10", "20", "unbounded"]
STREAMS = {  # fixed categorical order: slot 1 blue, slot 2 orange
    "agrawal": dict(name="Agrawal (median of 5 seeds)", color="#257de0", marker="o"),
    "elec2": dict(name="Elec2", color="#f47230", marker="s"),
}
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(Path(__file__).with_name("output") / "h3_dominance_by_budget.csv"))
    ap.add_argument("--threshold", type=float, default=protocol_threshold())
    args = ap.parse_args(argv)

    df = pd.read_csv(args.table, dtype={"budget": str})
    df = df[df["variant"] == "FULL"]
    x = list(range(len(BUDGETS)))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig, ax = plt.subplots(figsize=(6.0, 3.4))

    # Dominance needed for the top rule to reach the threshold: threshold * n_rules,
    # per stream (the unbounded runs end with different rule counts).
    for stream, ls in (("agrawal", "--"), ("elec2", ":")):
        d = df[df["stream"] == stream].set_index("budget").loc[BUDGETS]
        need = args.threshold * d["n_rules_median"].to_numpy()
        ax.plot(x, need, ls=ls, lw=1.2, color=INK_2, zorder=1)
        ax.annotate(f"needed for {args.threshold:g} ({STREAMS[stream]['name'].split(' ')[0]})",
                    (x[-1], need[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_2)

    ax.plot([x[0], x[-1]], [1.0, 1.0], color=INK_2, lw=1, zorder=1)
    ax.annotate("uniform", (x[-1], 1.0), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=8, color=INK_2)

    for stream, st in STREAMS.items():
        d = df[df["stream"] == stream].set_index("budget").loc[BUDGETS]
        med, p95, mx = (d[c].to_numpy() for c in ("dominance_median", "dominance_p95", "dominance_max"))
        ax.fill_between(x, med, p95, color=st["color"], alpha=0.15, lw=0, zorder=2)
        ax.plot(x, med, color=st["color"], lw=2, marker=st["marker"], ms=6,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3, label=st["name"])
        ax.plot(x, mx, ls="none", marker=st["marker"], ms=5, mfc="none",
                mec=st["color"], mew=1.2, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(0.8, 80)
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xticks(x, LABELS)
    ax.set_xlim(-0.3, len(x) - 0.3)
    ax.set_xlabel("Rule budget (max_rules)")
    ax.set_ylabel("Top-rule dominance\n(top activation × n_rules)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls="none", marker="o", mfc="none", mec=INK_2))
    l.append("maximum (hollow); band = median to p95")
    ax.legend(h, l, frameon=False, fontsize=8, loc="upper left")

    fig.subplots_adjust(right=0.74)
    out = os.path.dirname(args.table)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"h3_dominance_by_budget.{ext}"), dpi=300, bbox_inches="tight")
    print("saved", os.path.join(out, "h3_dominance_by_budget.{png,pdf}"))


if __name__ == "__main__":
    main()
