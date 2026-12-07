"""H2: shadow inference, preceding-block selection and matched evaluation.

Call before partial_fit, on the same already-scaled observation as model.predict.
Stable IDs must come from RuleObserver.ids_in_order(), not list indices.
Thresholds and block sizes come from protocol_config.json. See t19/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import json

import numpy as np


@dataclass
class ShadowPrediction:
    scores: np.ndarray
    prediction: int
    included_rule_ids: tuple[int, ...]
    normalized_activations: np.ndarray
    defined: bool
    reason: str


@dataclass
class ExclusionEffect:
    rule_id: int
    full: ShadowPrediction
    excluded: ShadowPrediction
    l1_change: Optional[float]
    prediction_changed: Optional[bool]


def shadow_predict_one(
    model,
    x: np.ndarray,
    rule_ids: Sequence[int],
    excluded_rule_id: Optional[int] = None,
) -> ShadowPrediction:
    """Reproduce Safe inference with one optional rule excluded.

    Reads existing rules and activations only; never changes model.rules,
    histograms, weights, buffers, RNG state or learning. Remaining activations
    are renormalized. With no exclusion, scores follow Safe._predict_one's
    ordered aggregation and np.argmax tie-breaking.

    Safe returns class 0 for an empty rule base or zero activation. We preserve
    that fallback, with zero scores, but mark it undefined for H2 comparisons.
    These zero vectors are not probability distributions. An absent exclusion
    ID raises KeyError: the caller must first check survival eligibility.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (model.n_features,):
        raise ValueError(f"x must have shape ({model.n_features},), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    rules = tuple(model.rules)
    ids = tuple(rule_ids)
    if len(ids) != len(rules) or len(set(ids)) != len(ids):
        raise ValueError("rule_ids must be unique and aligned with model.rules")
    if excluded_rule_id is not None and excluded_rule_id not in ids:
        raise KeyError(f"Rule {excluded_rule_id} is not currently present")

    keep = [k for k, rid in enumerate(ids) if rid != excluded_rule_id]
    included = tuple(ids[k] for k in keep)
    scores = np.zeros(model.n_classes, dtype=float)
    if not keep:
        return ShadowPrediction(scores, 0, included, np.zeros(0), False, "no_rules")

    acts, _ = model._compute_rule_activations_and_dists(x)
    acts = np.asarray(acts, dtype=float)
    if acts.shape != (len(rules),):
        raise ValueError("Activations are not aligned with model.rules")
    if not np.all(np.isfinite(acts)) or np.any(acts < 0):
        raise ValueError("Activations must be finite and nonnegative")
    remaining = acts[keep]
    total = float(remaining.sum())
    if total <= 0.0:
        return ShadowPrediction(
            scores, 0, included, np.zeros(len(keep)), False, "zero_activation"
        )

    norm = remaining / total
    for weight, k in zip(norm, keep):
        scores += weight * rules[k].class_probs()
    return ShadowPrediction(scores, int(np.argmax(scores)), included, norm, True, "ok")


def compare_rule_exclusion(
    model, x: np.ndarray, rule_ids: Sequence[int], excluded_rule_id: int
) -> ExclusionEffect:
    """Compare full and excluded scores at the same pre-learning model state.

    No label is needed. Accuracy and Macro-F1 require accumulating later labels
    over matched eligible observations and are not calculated by this helper.
    Undefined diagnostics produce None effects, never misleading zero effects.
    """
    full = shadow_predict_one(model, x, rule_ids)
    excluded = shadow_predict_one(model, x, rule_ids, excluded_rule_id)
    valid = full.defined and excluded.defined
    return ExclusionEffect(
        rule_id=excluded_rule_id,
        full=full,
        excluded=excluded,
        l1_change=float(np.abs(full.scores - excluded.scores).sum()) if valid else None,
        prediction_changed=full.prediction != excluded.prediction if valid else None,
    )


def binary_metrics(y, predictions):
    """Accuracy and fixed-two-class Macro-F1, zero F1 for undefined classes."""
    y = np.asarray(y, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    if len(y) == 0:
        return {"accuracy": None, "macro_f1": None}
    if y.shape != predictions.shape:
        raise ValueError("Labels and predictions must have the same shape")
    f1s = []
    for c in (0, 1):
        tp = int(np.sum((y == c) & (predictions == c)))
        fp = int(np.sum((y != c) & (predictions == c)))
        fn = int(np.sum((y == c) & (predictions != c)))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return {"accuracy": float(np.mean(y == predictions)), "macro_f1": float(np.mean(f1s))}


def select_pairs(history, live_ids, class_probs, h2_config, *, match_controls=True):
    """Select using only a completed discovery block and its end state.

    Rules need finite activation shares throughout the discovery block and
    must still exist at selection. A constant activation has undefined Pearson
    correlation. All retained pairs are recorded, including ineligible ones.
    One comparison per redundant target is selected; the partner has highest
    correlation, then lowest TV, then lowest stable ID. Controls require the
    same full-block history and no redundant partner, including partners other
    than the selected one. Relative tolerance is measured against the target.
    H4 can set match_controls=False to use identical pair criteria without
    selecting exclusion controls. Existing H2 calls keep the default True.
    """
    live_ids = list(live_ids)
    complete = {}
    contributions = {}
    for rid in live_ids:
        if history and all(rid in row and row[rid][1] is not None for row in history):
            values = np.array([row[rid] for row in history], dtype=float)
            complete[rid] = values[:, 0]
            contributions[rid] = float(values[:, 1].mean())
    pairs = []
    partners = {rid: [] for rid in live_ids}
    for a, b in combinations(live_ids, 2):
        row = dict(rule_a=a, rule_b=b, correlation=None, tv_distance=None,
                   redundant=False, status="insufficient_history")
        if a in complete and b in complete:
            va, vb = complete[a], complete[b]
            if np.ptp(va) == 0.0 or np.ptp(vb) == 0.0:
                row["status"] = "undefined_correlation"
            else:
                correlation = float(np.corrcoef(va, vb)[0, 1])
                if not np.isfinite(correlation):
                    row["status"] = "undefined_correlation"
                else:
                    tv = float(0.5 * np.abs(class_probs[a] - class_probs[b]).sum())
                    redundant = bool(correlation >= h2_config["min_activation_correlation"]
                                     and tv <= h2_config["max_class_distribution_tv_distance"])
                    row.update(correlation=correlation, tv_distance=tv,
                               redundant=redundant, status="eligible")
                    if redundant and match_controls:
                        partners[a].append((b, correlation, tv))
                        partners[b].append((a, correlation, tv))
        pairs.append(row)
    # H4 uses this same pair definition without the H2 exclusion experiment.
    controls = []
    if not match_controls:
        return pairs, controls
    for target in sorted(rid for rid in live_ids if partners[rid]):
        partner = min(partners[target], key=lambda p: (-p[1], p[2], p[0]))[0]
        share = contributions[target]
        candidates = [rid for rid in complete if rid != target and not partners[rid]
                      and abs(contributions[rid] - share)
                      <= h2_config["control_contribution_rel_tolerance"] * share]
        control = min(candidates, key=lambda rid: (abs(contributions[rid] - share), rid)) if candidates else None
        controls.append(dict(target_id=target, partner_id=partner, control_id=control,
                             target_contribution=share,
                             control_contribution=contributions.get(control),
                             status="selected" if control is not None else "insufficient_controls"))
    return pairs, controls


CSV_FIELDS = {
    "h2_activations.csv": ["t", "block", "rule_id", "activation", "normalized_contribution"],
    "h2_pairs.csv": ["discovery_block", "selection_t", "rule_a", "rule_b", "correlation",
                     "tv_distance", "redundant", "status"],
    "h2_controls.csv": ["discovery_block", "evaluation_block", "selection_t", "target_id",
                        "partner_id", "control_id", "target_contribution", "control_contribution", "status"],
    "h2_exclusions.csv": ["t", "discovery_block", "evaluation_block", "target_id", "partner_id", "control_id",
                          "y", "full_prediction", "target_prediction", "control_prediction", "full_scores",
                          "target_scores", "control_scores", "target_l1", "control_l1", "target_disagreement",
                          "control_disagreement"],
    "h2_comparisons.csv": ["discovery_block", "evaluation_block", "target_id", "partner_id", "control_id",
                           "n_block_observations", "n_joint_present", "n_valid", "n_missing_survival", "n_undefined",
                           "status", "eligible", "target_l1", "control_l1", "l1_effect", "target_disagreement",
                           "control_disagreement", "disagreement_effect", "full_accuracy", "target_accuracy",
                           "control_accuracy", "target_accuracy_delta", "control_accuracy_delta", "accuracy_effect",
                           "full_macro_f1", "target_macro_f1", "control_macro_f1", "target_macro_f1_delta",
                           "control_macro_f1_delta", "macro_f1_effect"],
    "h2_blocks.csv": ["block", "t_start", "n_observations", "partial", "n_retained_at_selection",
                      "n_pairs", "n_assessable_pairs", "n_redundant_pairs", "redundant_share_assessable",
                      "n_selected_targets", "n_targets_without_controls", "n_eligible_comparisons"],
}


class H2Recorder:
    """Call record(t, x, y) after prediction and before learning, then finish().

    The recorder owns block timing relative to config warmup. Selection happens
    at the FIRST observation of the next block, before it is inspected. This
    uses only previous activations and the model after the previous learning
    step. The same triple and selection are frozen for that evaluation block.
    With outdir, saves comparisons only; detailed=True saves all diagnostic CSVs.
    Without outdir, retains diagnostic rows in memory for tests and inspection.
    """
    def __init__(self, model, ids, config, outdir=None, detailed=False):
        self.model, self.ids, self.config = model, ids, config
        if model.n_classes != 2:
            raise ValueError("The T19 evaluation protocol requires two classes")
        self.warmup = int(config["preprocessing"]["warmup"])
        self.block_size = int(config["evaluation"]["block_size"])
        self.h2 = config["h2"]
        if self.block_size < 2 or self.h2["pair_window_blocks"] != 1:
            raise ValueError("H2 requires one discovery block of at least two observations")
        if not config["evaluation"]["exclude_partial_final_block_from_block_analyses"]:
            raise ValueError("This implementation requires exclusion of partial blocks")
        if not (0 <= self.h2["control_contribution_rel_tolerance"]):
            raise ValueError("Control tolerance must be nonnegative")
        self.block = 0
        self.history = []
        self.active = []
        self.comparisons = []
        self.blocks = []
        self.pending_without_next = []
        self.counts = Counter()
        # Descriptive only: summaries use actual pre-learning rule count, not budget.
        self._block_activation = {}
        self._activation_by_rules = {}
        self._last_t = self.warmup - 1
        self._finished = False
        self._writers, self._files, self.rows = {}, {}, {}
        if outdir is not None:
            outdir = Path(outdir)
            outdir.mkdir(parents=True, exist_ok=True)
            for name, fields in CSV_FIELDS.items():
                if not detailed and name != "h2_comparisons.csv":
                    continue
                f = (outdir / name).open("w", newline="", encoding="utf-8")
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                self._files[name], self._writers[name] = f, writer
        else:
            self.rows = {name: [] for name in CSV_FIELDS}

    def _emit(self, name, row):
        if name in self._writers:
            self._writers[name].writerow(row)
        elif name in self.rows:
            self.rows[name].append(dict(row))

    def record(self, t, x, y):
        if self._finished:
            raise RuntimeError("Cannot record after finish()")
        if t != self._last_t + 1:
            raise ValueError("Record every scored observation consecutively from warmup")
        if y not in (0, 1):
            raise ValueError("Labels must be 0 or 1")
        if len(self.history) == self.block_size:
            self._close_block(has_next=True)
        self._last_t = int(t)
        ids = list(self.ids())
        if len(ids) != len(self.model.rules) or len(set(ids)) != len(ids):
            raise ValueError("Stable IDs must align with the current model rules")
        x = np.asarray(x, dtype=float)
        if x.shape != (self.model.n_features,) or not np.isfinite(x).all():
            raise ValueError("Use a finite, already-scaled one-dimensional observation")
        acts, _ = self.model._compute_rule_activations_and_dists(x)
        acts = np.asarray(acts, dtype=float)
        if acts.shape != (len(ids),):
            raise ValueError("Activations must align with stable rule IDs")
        if not np.isfinite(acts).all() or np.any(acts < 0):
            raise ValueError("Invalid activations")
        total = float(acts.sum())
        stats = self._block_activation.setdefault(len(ids), Counter())
        stats["n_observations"] += 1
        if len(ids):
            stats["n_nonempty"] += 1
            stats["raw_mean_sum"] += float(acts.mean())
            stats["raw_max_sum"] += float(acts.max())
        if total > 0:
            shares = acts / total
            stats["n_normalized"] += 1
            stats["max_share_sum"] += float(shares.max())
            stats["concentration_sum"] += float(np.square(shares).sum())
        hist = {}
        for rid, act in zip(ids, acts):
            norm = float(act / total) if total > 0 else None
            hist[rid] = (float(act), norm)
            self._emit("h2_activations.csv", dict(t=t, block=self.block, rule_id=rid,
                       activation=float(act), normalized_contribution=norm))
        self.history.append(hist)

        full, exclusions = None, {}
        alive = set(ids)
        for plan in self.active:
            if plan["control_id"] is None:
                continue
            if not {plan["target_id"], plan["partner_id"], plan["control_id"]} <= alive:
                plan["missing"] += 1
                continue
            plan["joint"] += 1
            if full is None:
                full = shadow_predict_one(self.model, x, ids)
            for rid in (plan["target_id"], plan["control_id"]):
                if rid not in exclusions:
                    exclusions[rid] = shadow_predict_one(self.model, x, ids, rid)
            target, control = exclusions[plan["target_id"]], exclusions[plan["control_id"]]
            if not (full.defined and target.defined and control.defined):
                plan["undefined"] += 1
                continue
            lt = float(np.abs(full.scores - target.scores).sum())
            lc = float(np.abs(full.scores - control.scores).sum())
            dt, dc = target.prediction != full.prediction, control.prediction != full.prediction
            plan["outcomes"].append((int(y), full.prediction, target.prediction, control.prediction, lt, lc, dt, dc))
            self._emit("h2_exclusions.csv", dict(
                t=t, discovery_block=plan["discovery_block"], evaluation_block=self.block,
                target_id=plan["target_id"], partner_id=plan["partner_id"], control_id=plan["control_id"],
                y=int(y), full_prediction=full.prediction, target_prediction=target.prediction,
                control_prediction=control.prediction, full_scores=json.dumps(full.scores.tolist()),
                target_scores=json.dumps(target.scores.tolist()), control_scores=json.dumps(control.scores.tolist()),
                target_l1=lt, control_l1=lc, target_disagreement=bool(dt), control_disagreement=bool(dc)))

    def _comparison(self, plan, partial):
        values = plan["outcomes"]
        eligible = bool(not partial and plan["control_id"] is not None
                        and len(values) >= self.h2["min_joint_eligible_observations"])
        status = ("partial_evaluation_block" if partial else
                  "insufficient_controls" if plan["control_id"] is None else
                  "eligible" if eligible else "insufficient_joint_observations")
        row = dict(discovery_block=plan["discovery_block"], evaluation_block=self.block,
                   target_id=plan["target_id"], partner_id=plan["partner_id"], control_id=plan["control_id"],
                   n_block_observations=len(self.history), n_joint_present=plan["joint"], n_valid=len(values),
                   n_missing_survival=plan["missing"], n_undefined=plan["undefined"], status=status, eligible=eligible)
        if values:
            a = np.array(values)
            full = binary_metrics(a[:, 0], a[:, 1])
            target = binary_metrics(a[:, 0], a[:, 2])
            control = binary_metrics(a[:, 0], a[:, 3])
            row.update(target_l1=float(a[:, 4].mean()), control_l1=float(a[:, 5].mean()),
                       l1_effect=float((a[:, 4] - a[:, 5]).mean()),
                       target_disagreement=float(a[:, 6].mean()), control_disagreement=float(a[:, 7].mean()),
                       disagreement_effect=float((a[:, 6] - a[:, 7]).mean()))
            for metric in ("accuracy", "macro_f1"):
                row.update({f"full_{metric}": full[metric], f"target_{metric}": target[metric],
                            f"control_{metric}": control[metric],
                            f"target_{metric}_delta": target[metric] - full[metric],
                            f"control_{metric}_delta": control[metric] - full[metric],
                            f"{metric}_effect": target[metric] - control[metric]})
        self.comparisons.append(row)
        self._emit("h2_comparisons.csv", row)
        self.counts[status] += 1

    def _close_block(self, has_next):
        partial = len(self.history) < self.block_size
        for plan in self.active:
            self._comparison(plan, partial)
        self.active = []
        live_ids = list(self.ids())
        pairs, controls = [], []
        if not partial:
            for n_rules, stats in self._block_activation.items():
                self._activation_by_rules.setdefault(n_rules, Counter()).update(stats)
            probs = {rid: rule.class_probs().copy() for rid, rule in zip(live_ids, self.model.rules)}
            pairs, controls = select_pairs(self.history, live_ids, probs, self.h2)
            self.counts["discovery_pairs_total"] += len(pairs)
            for row in pairs:
                if row["status"] != "insufficient_history":
                    self.counts["discovery_pairs_complete_history"] += 1
                if row["status"] == "eligible":
                    self.counts["discovery_pairs_defined_correlation"] += 1
                    if row["correlation"] >= self.h2["min_activation_correlation"]:
                        self.counts["discovery_pairs_pass_correlation"] += 1
                        if row["redundant"]:
                            self.counts["discovery_pairs_pass_both"] += 1
            self.counts["discovery_redundant_targets"] += len(controls)
            self.counts["discovery_targets_with_control"] += sum(c["control_id"] is not None for c in controls)
            self.counts["discovery_targets_without_control"] += sum(c["control_id"] is None for c in controls)
            selection_t = self.warmup + (self.block + 1) * self.block_size
            for row in pairs:
                self._emit("h2_pairs.csv", dict(discovery_block=self.block, selection_t=selection_t, **row))
                self.counts["pairs_" + row["status"]] += 1
            for row in controls:
                self._emit("h2_controls.csv", dict(discovery_block=self.block, evaluation_block=self.block + 1,
                           selection_t=selection_t, **row))
                plan = dict(**row, discovery_block=self.block, joint=0, missing=0, undefined=0, outcomes=[])
                if has_next:
                    self.active.append(plan)
                else:
                    self.pending_without_next.append(row)
        assessable = sum(r["status"] == "eligible" for r in pairs)
        redundant = sum(r["redundant"] for r in pairs)
        eligible = sum(r["evaluation_block"] == self.block and r["eligible"] for r in self.comparisons)
        row = dict(block=self.block, t_start=self.warmup + self.block * self.block_size,
                   n_observations=len(self.history), partial=partial, n_retained_at_selection=len(live_ids),
                   n_pairs=len(pairs), n_assessable_pairs=assessable, n_redundant_pairs=redundant,
                   redundant_share_assessable=redundant / assessable if assessable else None,
                   n_selected_targets=sum(c["control_id"] is not None for c in controls),
                   n_targets_without_controls=sum(c["control_id"] is None for c in controls),
                   n_eligible_comparisons=eligible)
        self.blocks.append(row)
        self._emit("h2_blocks.csv", row)
        self.counts["redundant_pairs"] += redundant
        self.block += 1
        self.history = []
        self._block_activation = {}

    def _diagnostics(self):
        """Full-block, pre-learning summaries; labels never enter these measures."""
        by_rules = []
        for n_rules, stats in sorted(self._activation_by_rules.items()):
            def mean(key, denominator):
                n = stats[denominator]
                return float(stats[key] / n) if n else None
            by_rules.append(dict(
                n_rules=n_rules, n_observations=stats["n_observations"],
                n_nonempty=stats["n_nonempty"], n_normalized=stats["n_normalized"],
                mean_raw_activation=mean("raw_mean_sum", "n_nonempty"),
                mean_max_raw_activation=mean("raw_max_sum", "n_nonempty"),
                mean_max_normalized_contribution=mean("max_share_sum", "n_normalized"),
                mean_normalized_concentration=mean("concentration_sum", "n_normalized"),
                uniform_contribution=1.0 / n_rules if n_rules else None))
        keys = ("discovery_pairs_total", "discovery_pairs_complete_history",
                "discovery_pairs_defined_correlation", "discovery_pairs_pass_correlation",
                "discovery_pairs_pass_both", "discovery_redundant_targets",
                "discovery_targets_with_control", "discovery_targets_without_control")
        funnel = {key: self.counts[key] for key in keys}
        evaluated = [r for r in self.comparisons if r["control_id"] is not None
                     and r["status"] != "partial_evaluation_block"]
        funnel.update(
            full_block_matched_comparisons=len(evaluated),
            eligible_comparisons=sum(r["eligible"] for r in evaluated),
            insufficient_joint_observations=sum(not r["eligible"] for r in evaluated),
            missing_survival_observations=sum(r["n_missing_survival"] for r in evaluated),
            undefined_exclusion_observations=sum(r["n_undefined"] for r in evaluated),
            matched_targets_without_following_block=sum(
                r["control_id"] is not None for r in self.pending_without_next),
            partial_block_comparisons=sum(r["status"] == "partial_evaluation_block" for r in self.comparisons))
        return dict(
            activation_by_rule_count=by_rules, eligibility=funnel,
            scope="Exploratory; scored observations in complete blocks only; pre-learning actual rule count.",
            definitions=dict(
                mean_raw_activation="Observation mean across existing rules, then mean across observations at this R.",
                mean_normalized_concentration="Mean sum of squared normalized contributions; uniform baseline is 1/R.",
                counts="Pairs are pair-block occurrences; targets and comparisons are target-block occurrences. Observation counts may repeat across comparisons.",
                missing="Empty rule bases have no raw mean; zero total activation has no normalized summaries. Undefined means are null.",
                timing="No future inputs or labels construct current activations or discovery selections. The final discovery block can lack a following evaluation block."))

    def finish(self):
        if not self._finished:
            if self.history:
                self._close_block(has_next=False)
            self._finished = True
            for f in self._files.values():
                f.close()
        eligible = [r for r in self.comparisons if r["eligible"]]
        outcomes = ["target_l1", "control_l1", "l1_effect", "target_disagreement", "control_disagreement",
                    "disagreement_effect", "target_accuracy_delta", "control_accuracy_delta", "accuracy_effect",
                    "target_macro_f1_delta", "control_macro_f1_delta", "macro_f1_effect"]
        return dict(status="ok" if eligible else "insufficient_contrast", n_scored=self._last_t - self.warmup + 1,
                    n_full_blocks=sum(not b["partial"] for b in self.blocks),
                    n_eligible_comparisons=len(eligible),
                    n_joint_diagnostic_rows=sum(r["n_valid"] for r in eligible),
                    n_targets_without_following_block=len(self.pending_without_next),
                    counts=dict(self.counts),
                    exploratory=self._diagnostics(),
                    aggregation="equal_weight_mean_over_eligible_target_block_comparisons",
                    **{key: float(np.mean([r[key] for r in eligible])) if eligible else None for key in outcomes})
