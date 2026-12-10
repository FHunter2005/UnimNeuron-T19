"""
EXPLORATORY, post-results analyses (not part of the frozen protocol).

1. Parity: re-run outputs vs the committed protocol runs (summary + churn).
2. Rule-creation criteria: share of scored creations per criterion, and how often
   each ends as create_discarded (immediately removed by the budget cap).
3. H3 sensitivity: per-run AUC of top-rule purity vs top-rule correctness
   (preferred class == y), with no 0.5 threshold, and restricted to steps where the
   top normalized activation is >= c / R (c = 1, 1.5, 2).

    python t19/analysis/exploratory_creation_criteria/analyse.py
"""
import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUN_RE = re.compile(r"^(?P<variant>FULL|NO_W)_b(?P<budget>inf|\d+)_s(?P<seed>none|\d+)$")
BUDGET_ORDER = {"3": 0, "5": 1, "10": 2, "20": 3, "inf": 4}
AGRAWAL_PHASES = [("pre", 200, 2000), ("transition", 2000, 3000), ("post", 3000, 10**9)]


def runs(root):
    for d in sorted(glob.glob(os.path.join(root, "*", "*"))):
        m = RUN_RE.match(os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "summary.json")):
            yield os.path.basename(os.path.dirname(d)), os.path.basename(d), m.groupdict(), d


# ---------------------------------------------------------------- parity

def parity(root, frozen):
    rows = []
    for stream, run, meta, d in runs(root):
        f = os.path.join(frozen, stream, run)
        new_s = json.load(open(os.path.join(d, "summary.json")))
        old_s = json.load(open(os.path.join(f, "summary.json")))
        new_c = json.load(open(os.path.join(d, "churn_summary.json")))
        old_c = json.load(open(os.path.join(f, "churn_summary.json")))
        rows.append(dict(stream=stream, run=run,
                         final_equal=new_s["final"] == old_s["final"],
                         confusion_equal=new_s["confusion_cum"] == old_s["confusion_cum"],
                         survival_equal=("survival" not in old_s) or new_s["survival"] == old_s["survival"],
                         clipping_label_equal=(new_s["clipping"] == old_s["clipping"]
                                               and new_s.get("label_check") == old_s.get("label_check")),
                         churn_equal=new_c == old_c))
    df = pd.DataFrame(rows)
    df["all_equal"] = df[["final_equal", "confusion_equal", "survival_equal", "clipping_label_equal", "churn_equal"]].all(axis=1)
    return df


# ------------------------------------------------------- creation criteria

def criteria_per_run(root):
    rows, phase_rows = [], []
    for stream, run, meta, d in runs(root):
        c = pd.read_csv(os.path.join(d, "creation_criteria.csv"))
        n_scored = json.load(open(os.path.join(d, "summary.json")))["n_scored"]
        c = c[c.scored]
        disc = c.outcome.eq("create_discarded")
        rng = c.criterion.eq("range")
        far_only = c.criterion.eq("far")
        both = rng & c.far
        base = dict(stream=stream, run=run, **meta)
        rows.append(dict(
            base, n_scored=n_scored, creations=len(c),
            creations_per_1000=1000 * len(c) / n_scored,
            share_range=rng.mean(), share_range_low=c.range_low.mean(), share_range_high=c.range_high.mean(),
            share_range_and_far=both.mean(), share_range_only=(rng & ~c.far).mean(),
            share_far_only=far_only.mean(),
            discarded=int(disc.sum()), share_discarded=disc.mean(),
            discard_rate_range=disc[rng].mean() if rng.any() else np.nan,
            discard_rate_far=disc[far_only].mean() if far_only.any() else np.nan,
            share_of_discards_from_range=rng[disc].mean() if disc.any() else np.nan,
            share_of_discards_range_only=(rng & ~c.far)[disc].mean() if disc.any() else np.nan,
        ))
        if stream == "agrawal":
            for ph, a, b in AGRAWAL_PHASES:
                s = c[(c.t >= a) & (c.t < b)]
                n_obs = min(b, 20000) - a
                phase_rows.append(dict(base, phase=ph, creations=len(s),
                                       creations_per_1000=1000 * len(s) / n_obs,
                                       share_range=s.criterion.eq("range").mean() if len(s) else np.nan,
                                       share_discarded=s.outcome.eq("create_discarded").mean() if len(s) else np.nan))
    df = pd.DataFrame(rows)
    df["_o"] = df.budget.map(BUDGET_ORDER)
    df = df.sort_values(["stream", "variant", "_o", "seed"]).drop(columns="_o")
    return df, pd.DataFrame(phase_rows)


def criteria_by_budget(df):
    g = df.groupby(["stream", "variant", "budget"], sort=False)
    out = g.agg(n_runs=("run", "size"), creations=("creations", "sum"),
                creations_per_1000=("creations_per_1000", "median"),
                share_range=("share_range", "median"),
                share_range_low=("share_range_low", "median"),
                share_range_high=("share_range_high", "median"),
                share_range_and_far=("share_range_and_far", "median"),
                share_range_only=("share_range_only", "median"),
                share_far_only=("share_far_only", "median"),
                share_discarded=("share_discarded", "median"),
                discard_rate_range=("discard_rate_range", "median"),
                discard_rate_far=("discard_rate_far", "median"),
                share_of_discards_from_range=("share_of_discards_from_range", "median"),
                share_range_min=("share_range", "min"), share_range_max=("share_range", "max"))
    return out.reset_index()


# --------------------------------------------------------- H3 sensitivity

def auc(score, label):
    """P(score_pos > score_neg) + 0.5 P(tie); label True = positive (correct)."""
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def block_bootstrap_ci(score, label, block=500, B=1000, seed=0, ci=0.95):
    n = len(score)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n, block)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(starts), nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[pick]])[:n]
        v = auc(score[idx], label[idx])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.quantile(vals, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return lo, hi


def h3_per_run(root, cs=(1.0, 1.5, 2.0), boot=True):
    rows = []
    for stream, run, meta, d in runs(root):
        s = pd.read_csv(os.path.join(d, "h3_steps.csv"))
        score = s.purity.to_numpy(float)
        lab = s.correct.astype(bool).to_numpy()
        dom = (s.top_norm_act * s.n_rules).to_numpy()
        row = dict(stream=stream, run=run, **meta, n=len(s), share_correct=lab.mean(),
                   purity_median=float(np.median(score)), n_purity_ties=int(len(score) - len(np.unique(score))),
                   auc_all=auc(score, lab))
        if boot:
            row["auc_all_lo"], row["auc_all_hi"] = block_bootstrap_ci(score, lab)
        for c in cs:
            m = dom >= c
            row[f"n_dom{c:g}"] = int(m.sum())
            row[f"n_wrong_dom{c:g}"] = int((~lab[m]).sum())
            row[f"auc_dom{c:g}"] = auc(score[m], lab[m]) if m.sum() >= 2 else np.nan
        row["n_strong_protocol"] = int(s.strong.astype(bool).sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    df["_o"] = df.budget.map(BUDGET_ORDER)
    return df.sort_values(["stream", "variant", "_o", "seed"]).drop(columns="_o")


def h3_by_budget(df, cs=(1.0, 1.5, 2.0)):
    out = []
    for (stream, variant, budget), g in df.groupby(["stream", "variant", "budget"], sort=False):
        row = dict(stream=stream, variant=variant, budget=budget, n_runs=len(g),
                   auc_all_median=g.auc_all.median(), auc_all_min=g.auc_all.min(), auc_all_max=g.auc_all.max(),
                   n_runs_ci_above_05=int((g.auc_all_lo > 0.5).sum()) if "auc_all_lo" in g else np.nan,
                   n_runs_ci_below_05=int((g.auc_all_hi < 0.5).sum()) if "auc_all_hi" in g else np.nan)
        if len(g) >= 5:
            row["wilcoxon_p_greater"] = wilcoxon(g.auc_all - 0.5, alternative="greater", method="exact").pvalue
        for c in cs:
            row[f"auc_dom{c:g}_median"] = g[f"auc_dom{c:g}"].median()
            row[f"n_dom{c:g}_median"] = g[f"n_dom{c:g}"].median()
        out.append(row)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "t19", "results_protocol", "exploratory_creation_criteria"))
    ap.add_argument("--frozen", default=os.path.join(ROOT, "t19", "results_protocol", "main"))
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    par = parity(a.runs, a.frozen)
    par.to_csv(os.path.join(a.out, "parity.csv"), index=False)
    print(f"PARITY: {par.all_equal.sum()}/{len(par)} runs identical to the frozen runs")
    if not par.all_equal.all():
        print(par[~par.all_equal].to_string(index=False))

    cr, ph = criteria_per_run(a.runs)
    cb = criteria_by_budget(cr)
    cr.to_csv(os.path.join(a.out, "criteria_per_run.csv"), index=False)
    cb.to_csv(os.path.join(a.out, "criteria_by_budget.csv"), index=False)
    ph.to_csv(os.path.join(a.out, "criteria_by_phase_agrawal.csv"), index=False)
    print("\nCREATION CRITERIA (scored creations; medians over seeds for Agrawal)")
    print(cb.round(3).to_string(index=False))
    print("\nAgrawal FULL by phase (median over seeds)")
    print(ph[ph.variant == "FULL"].groupby(["budget", "phase"], sort=False)[
        ["creations_per_1000", "share_range", "share_discarded"]].median().round(3).to_string())

    h3 = h3_per_run(a.runs, boot=not a.no_boot)
    hb = h3_by_budget(h3)
    h3.to_csv(os.path.join(a.out, "h3_auc_per_run.csv"), index=False)
    hb.to_csv(os.path.join(a.out, "h3_auc_by_budget.csv"), index=False)
    print("\nH3 SENSITIVITY (AUC purity vs top-rule correctness)")
    print(hb.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
