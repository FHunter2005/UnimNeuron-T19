"""
H3: pre-label rule purity and reliability (t19/PROTOCOL.md, section 8).

Call record(t, x, y) for every scored observation AFTER model.predict and
BEFORE model.partial_fit. It only reads the model and never changes its state.

In run_protocol.prequential, pass the recorder as a hook (hooks=[h3]); the runner
calls it at exactly that point with (t, x_row, y_true, y_pred, model, obs).
"""
import csv
import os
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class H3RuleRow:
    t: int
    rule_id: int
    norm_act: float
    purity: float
    preferred_class: int


@dataclass
class H3StepRow:
    t: int
    y: int
    n_rules: int
    top_rule_id: int
    top_norm_act: float
    strong: bool
    purity: float
    preferred_class: int
    correct: bool


class H3Recorder:
    def __init__(self, model, ids, warmup=200, strong_min=0.5):
        self.model = model
        self.ids = ids                  # e.g. RuleObserver.ids_in_order
        self.warmup = int(warmup)
        self.strong_min = float(strong_min)
        self.rule_rows = []
        self.step_rows = []

    def record(self, t, x, y):
        if t < self.warmup:
            raise ValueError("H3 records scored observations only (t >= warmup)")
        rules = self.model.rules
        ids = self.ids()
        acts, _ = self.model._compute_rule_activations_and_dists(np.asarray(x, dtype=float))
        if len(rules) == 0 or acts.sum() <= 0:
            return None                 # no normalized activation defined

        norm = acts / acts.sum()
        probs = np.stack([r.class_probs() for r in rules])
        purity = probs.max(axis=1)
        pref = probs.argmax(axis=1)

        for k, rid in enumerate(ids):
            self.rule_rows.append(H3RuleRow(int(t), int(rid), float(norm[k]),
                                            float(purity[k]), int(pref[k])))

        k = int(np.argmax(norm))
        unique_top = np.sum(norm == norm[k]) == 1
        strong = bool(unique_top and norm[k] >= self.strong_min)
        row = H3StepRow(int(t), int(y), len(rules), int(ids[k]), float(norm[k]), strong,
                        float(purity[k]), int(pref[k]), bool(int(pref[k]) == int(y)))
        self.step_rows.append(row)
        return row

    def __call__(self, t, x_row, y_true, y_pred, model, obs):
        """Hook for run_protocol.prequential: called after predict, before learning."""
        self.record(t, x_row, y_true)

    def write(self, outdir, prefix=""):
        os.makedirs(outdir, exist_ok=True)
        for name, rows, cls in (("h3_steps.csv", self.step_rows, H3StepRow),
                                ("h3_rules.csv", self.rule_rows, H3RuleRow)):
            with open(os.path.join(outdir, prefix + name), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(cls.__dataclass_fields__))
                w.writeheader()
                w.writerows(asdict(r) for r in rows)