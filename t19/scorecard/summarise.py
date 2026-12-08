"""
Preliminary summary of the protocol runs: results table + timeline figure (M8).

Reads the run folders written by run_protocol.py and applies the frozen definitions of
PROTOCOL.md (blocks of 500 scored observations; H1 primary/strict event types from
protocol_config.json). Nothing here re-runs a model.

Usage (from the project root):

    python t19/scorecard/summarise.py                  # main runs
    python t19/scorecard/summarise.py --phase pilot

Writes to t19/scorecard/output/ (or a phase subfolder for pilot and smoke):
    runs.csv            one row per run (all metrics and H1 counts)
    table.md / .tex     aggregated table: Agrawal mean ± sd over seeds, Elec2 single run
    phases.md           Agrawal accuracy / Macro-F1 by phase (pre / transition / post)
    full_vs_no_w.csv    per-seed paired differences FULL − NO_W (descriptive, no p-values)
    timeline.png / .pdf recent accuracy / Macro-F1 and structural activity over time
    summary.json        H1 tallies and the headline numbers
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
T19 = os.path.dirname(HERE)
ROOT = os.path.dirname(T19)
if __package__ in (None, ""):
    sys.path.insert(0, ROOT)


from t19.common.run_protocol import macro_f1, load_config  # noqa: E402
from t19.h1_hidden_activity import h1_survival as sv  # noqa: E402

import numpy as np  # noqa: E402


# ------------------------------------------------------------------ reading

def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_run(folder: str) -> Dict[str, Any]:
    j = lambda name: json.load(open(os.path.join(folder, name), encoding="utf-8"))  # noqa: E731
    return dict(folder=folder, manifest=j("manifest.json"), summary=j("summary.json"),
                churn=j("churn_summary.json"),
                steps=read_csv(os.path.join(folder, "steps.csv")),
                events=read_csv(os.path.join(folder, "events.csv")),
                metrics=read_csv(os.path.join(folder, "metrics.csv")))


# --------------------------------------------------------------------- H1

def h1_blocks(steps, events, warmup: int, block_size: int, primary, strict) -> List[Dict[str, Any]]:
    """Full blocks of `block_size` scored steps, with the frozen H1 definitions (PROTOCOL.md section 6)."""
    scored = [s for s in steps if s["scored"] == "True"]
    by_t = {int(s["t"]): s for s in steps}
    ev_by_t: Dict[int, List[str]] = {}
    for e in events:
        if e["scored"] == "True":
            ev_by_t.setdefault(int(e["t"]), []).append(e["event"])

    out = []
    for b in range(len(scored) // block_size):            # partial last block excluded
        blk = scored[b * block_size:(b + 1) * block_size]
        t0, t1 = int(blk[0]["t"]), int(blk[-1]["t"])
        counts = {s["n_after"] for s in blk}
        constant = len(counts) == 1
        kinds = [k for t in range(t0, t1 + 1) for k in ev_by_t.get(t, [])]
        prev = by_t.get(t0 - 1)
        id_sets = {s["ids_after"] for s in blk} | ({prev["ids_after"]} if prev else set())
        out.append(dict(
            block=b, t_start=t0, t_end=t1, constant=constant,
            n_events=len(kinds),
            primary=constant and any(k in primary for k in kinds),
            strict=constant and any(k in strict for k in kinds),
            ids_changed=len(id_sets) > 1,
        ))
    return out


def last_membership_change(steps) -> Optional[int]:
    last, prev = None, None
    for s in steps:
        if prev is not None and s["ids_after"] != prev:
            last = int(s["t"])
        prev = s["ids_after"]
    return last


# ---------------------------------------------------------------- one row

def phase_metrics(metrics, pre_end: int, post_start: int) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, lo, hi in (("pre", 0, pre_end), ("transition", pre_end, post_start), ("post", post_start, 10**9)):
        cm = np.zeros((2, 2), int)
        for r in metrics:
            if lo <= int(r["t"]) < hi:
                cm[int(r["y"]), int(r["y_hat"])] += 1
        n = cm.sum()
        out[name] = dict(n=int(n), acc=float(np.trace(cm) / n) if n else None,
                         f1=macro_f1(cm) if n else None)
    return out


def run_row(run: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    man, summ, churn = run["manifest"], run["summary"], run["churn"]
    warmup, block = int(man["warmup"]), int(man["block_size"])
    blocks = h1_blocks(run["steps"], run["events"], warmup, block,
                       set(cfg["h1"]["primary_event_types"]), set(cfg["h1"]["strict_event_types"]))
    ys = [int(r["y"]) for r in run["metrics"]]
    n_scored = churn["n_scored"]
    by_type = churn["events_by_type"]
    row = dict(
        stream=man["run"]["stream"], variant=man["run"]["variant"], budget=man["run"]["budget"],
        seed=man["run"]["seed"],
        acc=summ["final"]["acc_cum"], macro_f1=summ["final"]["f1_cum"],
        acc_recent=summ["final"]["acc_recent"], f1_recent=summ["final"]["f1_recent"],
        majority_acc=max(np.mean(ys), 1 - np.mean(ys)),
        share_pred_1=float(np.mean([int(r["y_hat"]) for r in run["metrics"]])),
        n_rules_final=summ["final"]["n_rules"],
        n_rules_ever=churn["n_rules_ever"],
        churn_per_1000=churn["churn_per_1000"],
        creations_per_1000=1000.0 * churn["creations"] / n_scored,
        discard_share_of_creations=(by_type["create_discarded"] / churn["creations"]) if churn["creations"] else None,
        **{f"n_{k}": v for k, v in by_type.items()},
        n_full_blocks=len(blocks),
        n_constant_blocks=sum(b["constant"] for b in blocks),
        n_blocks_h1_primary=sum(b["primary"] for b in blocks),
        n_blocks_h1_strict=sum(b["strict"] for b in blocks),
        n_constant_blocks_ids_changed=sum(b["constant"] and b["ids_changed"] for b in blocks),
        h1_primary=any(b["primary"] for b in blocks),
        h1_strict=any(b["strict"] for b in blocks),
        last_membership_change_t=last_membership_change(run["steps"]),
        model_time_s=summ["timing_s"]["model_predict"] + summ["timing_s"]["model_learn"],
        observer_time_s=summ["timing_s"]["observer"],
        git_tag=man.get("git_tags_at_head"), protocol_version=man.get("protocol_version"),
        **sv.run_survival_summary(run["events"], run["steps"], warmup, block),
    )
    if row["stream"] == "agrawal":
        ph = cfg["streams"]["agrawal"]["phases"]
        pm = phase_metrics(run["metrics"], int(ph["pre_end_exclusive"]), int(ph["post_start_inclusive"]))
        for p, v in pm.items():
            row[f"acc_{p}"], row[f"f1_{p}"] = v["acc"], v["f1"]
        ps = phase_structure(run["events"], run["steps"], blocks,
                             int(ph["pre_end_exclusive"]), int(ph["post_start_inclusive"]))
        for p, v in ps.items():
            for k, val in v.items():
                row[f"{k}_{p}"] = val
    return row


PHASES = ("pre", "transition", "post")


def phase_of(t: int, pre_end: int, post_start: int) -> str:
    return "pre" if t < pre_end else ("transition" if t < post_start else "post")


def phase_structure(events, steps, blocks, pre_end: int, post_start: int) -> Dict[str, Dict[str, Any]]:
    """Structural activity per Agrawal phase (scored steps only).

    Rates are per 1,000 scored observations in that phase. "Replacements" are removals of
    previously retained rules (evict_prior + merge_removal), i.e. what the strict H1 counts.
    Blocks are assigned to the phase that contains their midpoint, since the phase
    boundaries (2,000 and 3,000) do not coincide with block boundaries.
    """
    n = {p: 0 for p in PHASES}
    for s in steps:
        if s["scored"] == "True":
            n[phase_of(int(s["t"]), pre_end, post_start)] += 1
    cnt = {p: dict(create_retained=0, create_discarded=0, evict_prior=0, merge_removal=0) for p in PHASES}
    for e in events:
        if e["scored"] == "True":
            cnt[phase_of(int(e["t"]), pre_end, post_start)][e["event"]] += 1
    blk = {p: dict(n=0, constant=0, primary=0, strict=0) for p in PHASES}
    for b in blocks:
        p = phase_of((b["t_start"] + b["t_end"]) // 2, pre_end, post_start)
        blk[p]["n"] += 1
        blk[p]["constant"] += b["constant"]
        blk[p]["primary"] += b["primary"]
        blk[p]["strict"] += b["strict"]
    out = {}
    for p in PHASES:
        c, k = cnt[p], n[p]
        creations = c["create_retained"] + c["create_discarded"]
        removals = c["create_discarded"] + c["evict_prior"] + c["merge_removal"]
        per = (lambda x: 1000.0 * x / k) if k else (lambda x: None)
        out[p] = dict(n_obs=k, churn=per(creations + removals),
                      retained_creations=per(c["create_retained"]),
                      replacements=per(c["evict_prior"] + c["merge_removal"]),
                      blocks=blk[p]["n"], constant_blocks=blk[p]["constant"],
                      h1_primary_blocks=blk[p]["primary"], h1_strict_blocks=blk[p]["strict"])
    return out


# -------------------------------------------------------------- aggregate

def mean_sd(vals, digits: int = 3) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.{digits}f}"
    return f"{statistics.mean(vals):.{digits}f} ± {statistics.stdev(vals):.{digits}f}"


TABLE_COLS = [
    ("Acc", "acc"), ("Macro-F1", "macro_f1"), ("Majority acc", "majority_acc"),
    ("Pred. class 1", "share_pred_1"), ("Rules (final)", "n_rules_final"),
    ("Creations /1000", "creations_per_1000"), ("Churn /1000", "churn_per_1000"),
    ("Discarded share", "discard_share_of_creations"),
]


def budget_label(b) -> str:
    return "∞" if b is None else str(b)


def budget_order(b) -> float:
    return float("inf") if b is None else float(b)


def groups(rows):
    """(stream, variant, budget) groups in a fixed order: stream, variant, budget ascending."""
    keys = sorted({(r["stream"], r["variant"], r["budget"]) for r in rows},
                  key=lambda k: (["agrawal", "elec2"].index(k[0]), ["FULL", "NO_W"].index(k[1]), budget_order(k[2])))
    for k in keys:
        yield k, [r for r in rows if (r["stream"], r["variant"], r["budget"]) == k]


def stream_label(s: str) -> str:
    return "Agrawal" if s == "agrawal" else "Elec2"


SURV_COLS = [
    ("Rules created", "n_rules_created_scored"), ("Discarded", "n_discarded_scored"),
    ("Retained new rules", "n_ever_retained_born_scored"), ("Censored", "n_censored"),
    ("KM median lifetime", "km_median_lifetime_retained"),
    ("Checkpoint survival", "checkpoint_survival_mean"), ("Min. checkpoint survival", "checkpoint_survival_min"),
]


def aggregate_survival(rows) -> List[Dict[str, str]]:
    out = []
    for (stream, variant, budget), grp in groups(rows):
        rec = {"Stream": stream_label(stream), "Variant": variant, "Budget": budget_label(budget), "Runs": str(len(grp))}
        for label, key in SURV_COLS:
            vals = [r[key] for r in grp]
            if key == "km_median_lifetime_retained" and any(v is None for v in vals):
                rec[label] = f"not reached ({sum(v is None for v in vals)}/{len(vals)})" if all(v is None for v in vals) \
                    else mean_sd([v for v in vals if v is not None], 1) + f" ({sum(v is None for v in vals)} not reached)"
            else:
                rec[label] = mean_sd(vals, 1 if key.startswith(("n_", "km_")) else 3)
        out.append(rec)
    return out


def aggregate(rows) -> List[Dict[str, str]]:
    out = []
    for (stream, variant, budget), grp in groups(rows):
            rec = {"Stream": stream_label(stream), "Variant": variant, "Budget": budget_label(budget),
                   "Runs": str(len(grp))}
            for label, key in TABLE_COLS:
                if key == "n_rules_final":
                    rec[label] = "/".join(sorted({str(r[key]) for r in grp}))
                else:
                    rec[label] = mean_sd([r[key] for r in grp], 1 if key.endswith("per_1000") else 3)
            rec["H1 primary"] = f"{sum(r['h1_primary'] for r in grp)}/{len(grp)}"
            rec["H1 strict"] = f"{sum(r['h1_strict'] for r in grp)}/{len(grp)}"
            out.append(rec)
    return out


def write_md(rows: List[Dict[str, str]], path: str, title: str, note: str = "") -> None:
    cols = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"**{title}**\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r[c] for c in cols) + " |\n")
        if note:
            f.write(f"\n{note}\n")


def write_tex(rows: List[Dict[str, str]], path: str, caption: str) -> None:
    cols = list(rows[0])
    esc = lambda s: s.replace("±", r"$\pm$").replace("_", r"\_").replace("%", r"\%")  # noqa: E731
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\scriptsize\n")
        f.write(f"\\caption{{{caption}}}\n\\begin{{tabular}}{{{'l' * 3 + 'c' * (len(cols) - 3)}}}\n\\toprule\n")
        f.write(" & ".join(esc(c) for c in cols) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(r[c]) for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ----------------------------------------------------------------- figure

def timeline_figure(runs: Dict[str, Dict[str, Any]], cfg, path_base: str, bin_size: int = 100) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [k for k in ("agrawal", "elec2") if k in runs]
    fig, axes = plt.subplots(2, len(panels), figsize=(5.2 * len(panels), 5.0), sharex="col", squeeze=False)
    ph = cfg["streams"]["agrawal"]["phases"]
    for j, key in enumerate(panels):
        run = runs[key]
        m = run["metrics"]
        t = np.array([int(r["t"]) for r in m])
        ax = axes[0][j]
        ax.plot(t, [float(r["acc_recent"]) for r in m], lw=1.2, label="Accuracy (last 500)")
        ax.plot(t, [float(r["f1_recent"]) for r in m], lw=1.2, label="Macro-F1 (last 500)")
        ax.set_ylim(0, 1)
        seed = run["manifest"]["run"]["seed"]
        ax.set_title(f"{'Agrawal (seed ' + str(seed) + ')' if key == 'agrawal' else 'Elec2'} – Safe FULL, budget 5",
                     fontsize=10)
        ax.legend(fontsize=8, loc="lower left", frameon=False)

        ax = axes[1][j]
        scored = [s for s in run["steps"] if s["scored"] == "True"]
        ts = np.array([int(s["t"]) for s in scored])
        ax.step(ts, [int(s["n_after"]) for s in scored], where="post", color="black", lw=1.4,
                label="Retained rules")
        disc = np.array([int(e["t"]) for e in run["events"]
                         if e["scored"] == "True" and e["event"] == "create_discarded"])
        edges = np.arange(ts[0], ts[-1] + bin_size + 1, bin_size)
        counts, _ = np.histogram(disc, bins=edges)
        ax2 = ax.twinx()
        ax2.bar(edges[:-1], counts, width=bin_size, align="edge", alpha=0.35, color="tab:red",
                label=f"Discarded creations per {bin_size}")
        ax2.set_ylim(0, bin_size * 1.05)
        ax.set_ylim(0, max(6, int(scored[-1]["n_after"]) + 1))
        ax.set_xlabel("Stream position t")
        if j == 0:
            axes[0][j].set_ylabel("Recent metric")
            ax.set_ylabel("Retained rules")
        if j == len(panels) - 1:
            ax2.set_ylabel(f"Discards per {bin_size} obs.")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left", frameon=False)
        if key == "agrawal":
            for a in (axes[0][j], ax):
                a.axvspan(int(ph["pre_end_exclusive"]), int(ph["post_start_inclusive"]),
                          color="grey", alpha=0.15, lw=0)
            axes[0][j].text((int(ph["pre_end_exclusive"]) + int(ph["post_start_inclusive"])) / 2, 0.95,
                            "drift", ha="center", va="top", fontsize=8, color="dimgrey")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    plt.close(fig)


def km_figure(runs, cfg, path_base: str) -> None:
    """Kaplan–Meier survival of ever-retained rules, FULL, one curve per budget, pooled over seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    for r in runs:
        mr = r["manifest"]["run"]
        if mr["variant"] != "FULL":
            continue
        life = sv.lifetimes(r["events"], len(r["steps"]), int(r["manifest"]["warmup"]))
        curves.setdefault((mr["stream"], mr["budget"]), []).extend(
            x for x in life if x["end_reason"] != "create_discarded")
    streams = [s for s in ("agrawal", "elec2") if any(k[0] == s for k in curves)]
    if not streams:
        return
    fig, axes = plt.subplots(1, len(streams), figsize=(5.2 * len(streams), 3.4), squeeze=False)
    for j, st in enumerate(streams):
        ax = axes[0][j]
        for (s2, b), life in sorted(curves.items(), key=lambda kv: budget_order(kv[0][1])):
            if s2 != st or not life:
                continue
            n_end = max(x["born_t"] + x["lifetime"] for x in life)
            t, s = sv.kaplan_meier([x["lifetime"] for x in life], [not x["censored"] for x in life])
            xs = np.concatenate([[0], t, [n_end]])
            ys = np.concatenate([[1.0], s, [s[-1] if s.size else 1.0]])
            ax.step(xs, ys, where="post", lw=1.5, label=f"budget {budget_label(b)} (n={len(life)})")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Lifetime (steps retained)")
        if j == 0:
            ax.set_ylabel("Share of rules still retained")
        ax.set_title(f"{stream_label(st)} – Safe FULL" + (" (pooled over seeds)" if st == "agrawal" else ""), fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    plt.close(fig)


# Ordinal blue ramp (dataviz reference palette steps 250/400/500/600/700, validated
# light-mode --ordinal): light = small budget, dark = large budget.
BUDGET_COLOURS = ["#8fd3c7", "#4fb8a6", "#009683", "#00705f", "#004a3f"]  # teal ramp, budget 3 (light) to unbounded (dark); paper colour rule


def budget_figure(runs, cfg, path_base: str, window: int = 500) -> None:
    """Accuracy (last 500) over time and churn per 500-observation block, one line per budget (FULL).

    Agrawal curves are means over seeds; Elec2 is a single run. The grey dashed line is the
    majority-class accuracy over the same recent window. Churn uses a symmetric-log axis so
    the unbounded budget (a few events per 1,000) stays visible next to ~2,000.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    for r in runs:
        mr = r["manifest"]["run"]
        if mr["variant"] == "FULL":
            by.setdefault((mr["stream"], mr["budget"]), []).append(r)
    streams = [s for s in ("agrawal", "elec2") if any(k[0] == s for k in by)]
    budgets = sorted({k[1] for k in by}, key=budget_order)
    if not streams or len(budgets) < 2:
        return
    colour = {b: BUDGET_COLOURS[min(i, len(BUDGET_COLOURS) - 1)] for i, b in enumerate(budgets)}
    ph = cfg["streams"]["agrawal"]["phases"]

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9a9a9a", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(2, len(streams), figsize=(5.4 * len(streams), 5.6), sharex="col", squeeze=False)
    for j, st in enumerate(streams):
        ax_acc, ax_ch = axes[0][j], axes[1][j]
        maj_ref = None
        for b in budgets:
            rs = by.get((st, b), [])
            if not rs:
                continue
            t = np.array([int(x["t"]) for x in rs[0]["metrics"]])
            acc = np.mean([[float(x["acc_recent"]) for x in r["metrics"]] for r in rs], axis=0)
            full = t >= t[0] + window - 1          # plot only once the recent window is full
            ax_acc.plot(t[full], acc[full], color=colour[b], lw=1.5, label=f"budget {budget_label(b)}")
            if maj_ref is None:     # labels do not depend on the budget: same reference for all
                mats = []
                for r in rs:
                    y = np.array([int(x["y"]) for x in r["metrics"]], float)
                    c = np.cumsum(np.insert(y, 0, 0.0))
                    n = np.minimum(np.arange(1, y.size + 1), window)
                    share1 = (c[1:] - c[np.arange(1, y.size + 1) - n]) / n
                    mats.append(np.maximum(share1, 1 - share1))
                full = t >= t[0] + window - 1
                maj_ref = (t[full], np.mean(mats, axis=0)[full])
            blocks = [[x for x in r["churn"]["blocks"] if not x["partial"]] for r in rs]
            k = min(len(bl) for bl in blocks)
            xb = np.array([blocks[0][i]["t_start"] + blocks[0][i]["n_obs"] - 1 for i in range(k)])
            yb = np.mean([[bl[i]["churn_per_1000"] for i in range(k)] for bl in blocks], axis=0)
            ax_ch.plot(xb, yb, color=colour[b], lw=1.5, marker="o", ms=2.5)
        if maj_ref is not None:
            ax_acc.plot(*maj_ref, color="#8a8a8a", lw=1.2, ls="--", label="majority class", zorder=0)
        ax_acc.set_ylim(0.4, 0.8)
        ax_ch.set_yscale("symlog", linthresh=10)
        ax_ch.set_ylim(0, 3000)
        ax_ch.set_yticks([0, 10, 100, 1000])
        ax_ch.set_yticklabels(["0", "10", "100", "1,000"])
        for ax in (ax_acc, ax_ch):
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            if st == "agrawal":
                ax.axvspan(int(ph["pre_end_exclusive"]), int(ph["post_start_inclusive"]), color="#9a9a9a",
                           alpha=0.15, lw=0)
        if st == "agrawal":
            ax_acc.text((int(ph["pre_end_exclusive"]) + int(ph["post_start_inclusive"])) / 2, 0.79, "drift",
                        ha="center", va="top", fontsize=8, color="#555555")
        n_seeds = len(by.get((st, budgets[0]), []))
        ax_acc.set_title(f"{stream_label(st)}" + (f" (mean over {n_seeds} seeds)" if st == "agrawal" else ""),
                         fontsize=10, color="#222222")
        ax_ch.set_xlabel("Stream position t")
        if j == 0:
            ax_acc.set_ylabel(f"Accuracy, last {window}")
            ax_ch.set_ylabel("Churn per 1,000 (500-obs. blocks)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200)
    plt.close(fig)
    plt.rcdefaults()


# ------------------------------------------------------------------- main

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="main", choices=["main", "pilot", "smoke"])
    ap.add_argument("--results", help="Input phase directory, containing <stream>/<run>/manifest.json.")
    ap.add_argument("--out", help="Directory for the generated tables and figures.")
    ap.add_argument("--figure-seed", type=int, default=None,
                    help="Agrawal seed for the timeline (default: first main seed)")
    args = ap.parse_args(argv)

    cfg, _ = load_config()
    src = args.results or os.path.join(ROOT, cfg["outputs"]["results_dir"], args.phase)
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(src, "*", "*", "manifest.json")))
    if not folders:
        sys.exit(f"no runs found under {src}")
    default_output = os.path.join(HERE, "output")
    if args.phase != "main":
        default_output = os.path.join(default_output, args.phase)
    outdir = args.out or default_output
    os.makedirs(outdir, exist_ok=True)

    runs = [load_run(f) for f in folders]
    rows = [run_row(r, cfg) for r in runs]
    rows.sort(key=lambda r: (r["stream"], r["variant"], budget_order(r["budget"]), r["seed"] if r["seed"] is not None else -1))

    with open(os.path.join(outdir, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    agg = aggregate(rows)
    note = ("Agrawal: mean ± sd over seeds " + ", ".join(map(str, sorted({r['seed'] for r in rows if r['stream'] == 'agrawal'})))
            + "; Elec2: one run. Safe model. Creations and churn per 1,000 scored observations. "
              "H1: runs with at least one constant-count block of 500 containing a primary (any removal) / "
              "strict (evict_prior or merge_removal) event.")
    write_md(agg, os.path.join(outdir, "table.md"), "Preliminary results (frozen protocol)", note)
    write_tex(agg, os.path.join(outdir, "table.tex"),
              "Preliminary predictive and structural results (Safe). " + note.split(". ", 1)[1])

    ref = int(cfg["model"]["max_rules_reference"])
    ag = [r for r in rows if r["stream"] == "agrawal" and r["budget"] == ref]
    ag_all = [r for r in rows if r["stream"] == "agrawal" and "acc_pre" in r]
    if ag_all:
        phase_note = ("pre: t < 2000, transition: 2000 ≤ t < 3000, post: t ≥ 3000 (scored observations only; "
                      "1,800 / 1,000 / 17,000 observations). Mean ± sd over seeds.")
        prow, srow = [], []
        for (st, v, b), g in groups(ag_all):
            head = {"Variant": v, "Budget": budget_label(b)}
            prow.append({**head, **{f"{lbl} {p}": mean_sd([r[f'{k}_{p}'] for r in g])
                                    for lbl, k in (("Acc", "acc"), ("F1", "f1")) for p in PHASES}})
            srow.append({**head,
                         **{f"Churn/1000 {p}": mean_sd([r[f'churn_{p}'] for r in g], 1) for p in PHASES},
                         **{f"Replacements/1000 {p}": mean_sd([r[f'replacements_{p}'] for r in g], 2) for p in PHASES},
                         **{f"Strict H1 blocks {p}": f"{sum(r[f'h1_strict_blocks_{p}'] for r in g)}/"
                                                     f"{sum(r[f'constant_blocks_{p}'] for r in g)}" for p in PHASES}})
        write_md(prow, os.path.join(outdir, "phases.md"), "Agrawal accuracy and Macro-F1 by phase", phase_note)
        write_md(srow, os.path.join(outdir, "phases_structure.md"), "Agrawal structural activity by phase",
                 phase_note + " Replacements: removals of previously retained rules (evict_prior + merge_removal). "
                 "Strict H1 blocks: constant-count blocks containing a replacement / all constant-count blocks, summed "
                 "over seeds; a block belongs to the phase containing its midpoint.")

    pairs = []
    for s in sorted({r["seed"] for r in ag}):
        a = next((r for r in ag if r["seed"] == s and r["variant"] == "FULL"), None)
        b = next((r for r in ag if r["seed"] == s and r["variant"] == "NO_W"), None)
        if a and b:
            pairs.append(dict(seed=s, **{f"d_{k}": a[k] - b[k] for k in
                                         ("acc", "macro_f1", "churn_per_1000", "creations_per_1000")}))
    if pairs:
        with open(os.path.join(outdir, "full_vs_no_w.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)

    fig_runs = {}
    seeds = sorted(r["manifest"]["run"]["seed"] for r in runs
                   if r["manifest"]["run"]["stream"] == "agrawal" and r["manifest"]["run"]["variant"] == "FULL")
    want = args.figure_seed if args.figure_seed is not None else (
        cfg["streams"]["agrawal"]["main_seeds"][0] if cfg["streams"]["agrawal"]["main_seeds"][0] in seeds
        else (seeds[0] if seeds else None))
    for r in runs:
        mr = r["manifest"]["run"]
        if mr["variant"] == "FULL" and mr["budget"] == ref and (mr["stream"] == "elec2" or mr["seed"] == want):
            fig_runs[mr["stream"]] = r
    if fig_runs:
        timeline_figure(fig_runs, cfg, os.path.join(outdir, "timeline"))

    surv = aggregate_survival(rows)
    write_md(surv, os.path.join(outdir, "survival.md"), "Rule lifetimes and survival",
             "Counts are per run (mean ± sd over Agrawal seeds). Rules created / discarded: in scored steps. "
             "Retained new rules: created in scored steps and not discarded at once. Censored: alive at stream end. "
             "KM median lifetime: Kaplan–Meier median, in steps, over all rules that were ever retained "
             "(not reached = more than half survive to the end). Checkpoint survival: share of rules present at one "
             "checkpoint (end of warm-up, then every 500 scored observations) still present at the next.")
    km_figure(runs, cfg, os.path.join(outdir, "survival_km"))
    budget_figure(runs, cfg, os.path.join(outdir, "budgets_timeline"))

    headline = dict(
        phase=args.phase, n_runs=len(rows),
        all_runs_frozen_tag=all(r["git_tag"] == "protocol-m6-freeze" for r in rows),
        h1=dict({f"{st}_{v}_b{budget_label(b)}": dict(primary=f"{sum(r['h1_primary'] for r in g)}/{len(g)}",
                                   strict=f"{sum(r['h1_strict'] for r in g)}/{len(g)}",
                                   constant_blocks=f"{sum(r['n_constant_blocks'] for r in g)}/{sum(r['n_full_blocks'] for r in g)}")
                 for (st, v, b), g in groups(rows)}),
        last_membership_change_t=sorted({r["last_membership_change_t"] for r in rows if r["last_membership_change_t"] is not None}),
        full_vs_no_w=pairs,
    )
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(headline, f, indent=2, default=str)

    print(open(os.path.join(outdir, "table.md"), encoding="utf-8").read())
    print(f"\nwritten to {outdir}")


if __name__ == "__main__":
    main()
