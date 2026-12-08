"""Build the paper figures from the published T19 outputs.

Usage (from the repository root, in the T19 environment with matplotlib):
    python t19/paper/make_figures.py
Writes recent_majority_agrawal.pdf, budget_tradeoff.pdf and activation_ceiling.pdf
to t19/paper/figures/. The colour rule is documented in t19/paper/COLOURS.md.

Inputs (all already in the repository):
    t19/scorecard/output/scorecard_per_run.csv           (36 runs: Fig. budget, Fig. activation)
    t19/scorecard/output/runs.csv                        (majority-class reference)
    t19/paper/data/agrawal_FULL_b5_s17_predictions.csv  (Agrawal seed 17, FULL, budget 5;
        copied from the H2 replay t19/h4_outputs/m10-variant-check/FULL/predictions.csv,
        which Git ignores. The replay reproduces the published run exactly:
        accuracy 0.5441, Macro-F1 0.4494.)
Only reads files; changes nothing in the repository.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- one style for every figure: Times-like text, 8 pt, IEEE column width ----
COL_W = 3.5  # inches, IEEE single column
# Colour rule (paper and slides): TEAL = the model's own output (accuracy, Macro-F1,
# predictions); GREY dashed = references (majority class, labels, thresholds);
# GREY solid = hidden churn (create-and-discard); PURPLE = genuine renewal of retained
# rules. Streams are told apart by panel or marker shape, never by colour.
# Teal/purple validated as a pair (CVD and normal-vision separation, light mode).
BLUE, ORANGE, AQUA = "#009683", "#9058b8", "#00b894"  # BLUE = teal, ORANGE = purple
INK, INK2, GRID, NEUTRAL = "#0b2f4f", "#5b6670", "#e3e6ec", "#9aa3ad"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BUDGETS = ["3", "5", "10", "20", "unbounded"]
BLABELS = ["3", "5", "10", "20", "none"]


def load_runs(t19):
    df = pd.read_csv(t19 / "scorecard/output/scorecard_per_run.csv", dtype={"max_rules": str})
    return df[df.variant == "FULL"].copy()


def panel_label(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, fontweight="bold", color=INK)


# ------------------------------------------------- recent-majority behaviour ---
def fig_recent_majority(t19, out):
    """Agrawal seed 17, FULL, budget 5: the model follows the recent majority class."""
    p = pd.read_csv(t19 / "paper/data/agrawal_FULL_b5_s17_predictions.csv")
    w = 500
    t = p.t.values
    acc = (p.y == p.prediction).rolling(w).mean()
    y1 = p.y.rolling(w).mean()
    maj = np.maximum(y1, 1 - y1)
    pred1 = p.prediction.rolling(w).mean()

    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.55), sharex=True,
                             gridspec_kw={"hspace": 0.34})
    for ax in axes:
        ax.axvspan(2000, 3000, color="#f0f0f0", zorder=0, lw=0)
    a = axes[0]
    a.plot(t, maj, color=NEUTRAL, ls="--", lw=1.2, label="majority rate, last 500 labels")
    a.plot(t, acc, color=BLUE, label="model accuracy")
    a.set_ylim(0.3, 0.8)
    a.set_ylabel("Accuracy\n(last 500)")
    a.legend(loc="lower right", ncol=2, handlelength=1.8, columnspacing=1.0)
    a.text(2500, 0.79, "drift", ha="center", va="top", fontsize=7, color=INK2)
    panel_label(a, "(a)")

    b = axes[1]
    b.plot(t, y1, color=NEUTRAL, ls="--", lw=1.2, label="labels of class 1")
    b.plot(t, pred1, color=BLUE, label="predictions of class 1")
    b.set_ylim(0, 1.05)
    b.set_ylabel("Share\n(last 500)")
    b.legend(loc="lower left", ncol=2, handlelength=1.8, columnspacing=1.0,
             bbox_to_anchor=(0.0, -0.02))
    panel_label(b, "(b)")
    b.set_xlabel("Stream position $t$")
    b.set_xlim(0, 20000)
    b.set_xticks([0, 5000, 10000, 15000, 20000])
    b.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
    for ax in axes:
        ax.yaxis.set_label_coords(-0.11, 0.5)
    fig.savefig(out / "recent_majority_agrawal.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ budget ---
def fig_budget(t19, out):
    df = load_runs(t19)
    x = np.arange(len(BUDGETS))
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.9), sharex=True,
                             gridspec_kw={"hspace": 0.28, "wspace": 0.42})
    for j, (stream, title) in enumerate([("agrawal", "Agrawal (5 seeds)"), ("elec2", "Elec2 (1 run)")]):
        d = df[df.stream == stream]
        a = axes[0, j]
        if stream == "agrawal":
            for _, g in d.groupby("seed"):
                g = g.set_index("max_rules").loc[BUDGETS]
                a.plot(x, g.macro_f1, color=BLUE, alpha=0.25, lw=0.8)
            m = d.groupby("max_rules").macro_f1.mean().loc[BUDGETS]
        else:
            m = d.set_index("max_rules").macro_f1.loc[BUDGETS]
        a.plot(x, m, color=BLUE, marker="o", ms=4, mec="white", mew=0.8)
        a.set_title(title, color=INK)
        a.set_ylabel("Macro-F1" if j == 0 else "")
        a.set_ylim(0.40, 0.47) if stream == "agrawal" else a.set_ylim(0.45, 0.60)

        b = axes[1, j]
        g = d.groupby("max_rules")[["immediate_discard_per_1000", "retained_creation_per_1000",
                                    "retained_removal_per_1000"]].mean().loc[BUDGETS]
        disc = 2 * g.immediate_discard_per_1000
        base = g.retained_creation_per_1000 + g.retained_removal_per_1000
        b.bar(x, disc, width=0.62, color=NEUTRAL, lw=0, label="create-and-discard")
        b.bar(x, base, bottom=disc, width=0.62, color=ORANGE, lw=0,
              label="changes to retained rules")
        b.set_ylim(0, 2100)
        b.set_ylabel("Churn per\n1,000 obs." if j == 0 else "")
        b.set_xticks(x)
        b.set_xticklabels(BLABELS)
        b.set_xlabel("Rule budget")
        b.grid(axis="x", visible=False)
        if stream == "elec2":
            v = base.loc["20"]
            b.annotate("changes to\nretained rules", xy=(3, disc.loc["20"] + v),
                       xytext=(2.6, 900), fontsize=6.5, color=INK2,
                       arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.11))
    fig.savefig(out / "budget_tradeoff.pdf")
    plt.close(fig)


# -------------------------------------------------------------- activation ---
def fig_activation(t19, out):
    df = load_runs(t19)
    x = np.arange(len(BUDGETS))
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.axhline(0.5, color=NEUTRAL, ls="--", lw=1.2)
    ax.text(4.35, 0.505, "H3 threshold 0.5", ha="right", va="bottom", fontsize=7, color=INK2)
    # analytic ceiling for rules with initial weights 1/d (Agrawal, d = 9), R = budget
    e, d = 0.5, 9
    hi, lo = e * (1 + 1 / d), e * (1 - 1 / d)
    for k, R in enumerate([3, 5]):
        ax.plot([k - 0.3, k + 0.3], [hi / (hi + (R - 1) * lo)] * 2, color=INK2, ls=":", lw=1.2)
    ax.text(0.33, 0.395, "ceiling if every rule has weights $1/d$", fontsize=6.5, color=INK2, va="center")
    for stream, col, mk, dx, lab in [("agrawal", BLUE, "o", -0.09, "Agrawal (each seed)"),
                                     ("elec2", "none", "s", 0.09, "Elec2")]:
        dd = df[df.stream == stream]
        for k, bgt in enumerate(BUDGETS):
            v = dd[dd.max_rules == bgt].max_top_normalized_activation.values
            ax.scatter(np.full(len(v), k + dx), v, s=16, facecolor=col, marker=mk,
                       edgecolor="white" if col != "none" else BLUE,
                       linewidth=0.6 if col != "none" else 1.0, zorder=3,
                       label=lab if k == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(BLABELS)
    ax.set_xlabel("Rule budget")
    ax.set_ylabel("Largest normalized\nactivation in run")
    ax.set_ylim(0, 0.6)
    ax.set_xlim(-0.5, 4.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8))
    fig.savefig(out / "activation_ceiling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--t19", type=Path, default=here.parent, help="t19 folder of the repository")
    ap.add_argument("--out", type=Path, default=here / "figures", help="output folder")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_recent_majority(a.t19, a.out)
    fig_budget(a.t19, a.out)
    fig_activation(a.t19, a.out)
    print("figures written to", a.out)
