"""
Tests for t19/rule_logger.py.  Run from the project root:

    python -m unittest discover -s t19/tests -v
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "t19"))

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe  # noqa: E402
from rule_logger import CREATION_TYPES, REMOVAL_TYPES, RuleObserver  # noqa: E402


def make_model(**kw):
    params = dict(n_features=3, n_classes=2, random_state=0)
    params.update(kw)
    return EvolvingNeuroFuzzyUnimSafe(**params)


def run_stream(model, n=1500, warmup=200, seed=0, d=3):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0.5).astype(int)
    obs = RuleObserver(model, warmup=warmup)
    preds = []
    for t in range(n):
        preds.append(int(model.predict(X[t:t + 1])[0]) if t >= warmup else -1)
        obs.begin_step(t)
        model.partial_fit(X[t:t + 1], y[t:t + 1])
        obs.end_step()
    return obs, np.array(preds)


class TestEventTypes(unittest.TestCase):
    """Force each event type deterministically through the model's own _create_rule."""

    def test_retained_replacement_discarded(self):
        m = make_model(max_rules=2)
        obs = RuleObserver(m, warmup=1)
        x = np.zeros(3)

        obs.begin_step(0); m._create_rule(x, 0, sigma=0.5); obs.end_step()   # id 0 retained
        obs.begin_step(1); m._create_rule(x, 1, sigma=0.5); obs.end_step()   # id 1 retained
        # Old rule 0 and new rule 2 both have support 1; argmin picks index 0 -> replacement.
        obs.begin_step(2); m._create_rule(x, 0, sigma=0.5); obs.end_step()
        # All retained rules have support > 1 -> the new rule is the one deleted.
        for r in m.rules:
            r.support = 5
        obs.begin_step(3); m._create_rule(x, 0, sigma=0.5); obs.end_step()

        kinds = [(e.t, e.event, e.rule_id, e.related_id) for e in obs.events]
        self.assertEqual(kinds, [
            (0, "create_retained", 0, None),
            (1, "create_retained", 1, None),
            (2, "create_retained", 2, 0),
            (2, "evict_prior", 0, 2),
            (3, "create_discarded", 3, None),
        ])
        self.assertEqual(obs.ids_in_order(), [1, 2])
        self.assertEqual(obs.events[3].age, 2)          # rule 0 born t=0, evicted t=2

        # Hand-counted churn: scored steps t=1..3 (warmup=1) -> 3 observations;
        # creations 3 (t1, t2, t3), removals 2 (t2 evict, t3 discard).
        s = obs.churn_summary(block_size=2)
        self.assertEqual((s["n_scored"], s["creations"], s["removals"]), (3, 3, 2))
        self.assertAlmostEqual(s["churn_per_1000"], 5000.0 / 3)
        self.assertEqual([(b["n_obs"], b["partial"], b["creations"], b["removals"]) for b in s["blocks"]],
                         [(2, False, 2, 1), (1, True, 1, 1)])

    def test_merge_removal(self):
        # tau_merge=0 and minimal support thresholds: every eligible creation merges.
        m = make_model(max_rules=None, min_rules_for_merge=1, min_support_for_merge=1, tau_merge=0.0)
        obs, _ = run_stream(m, n=600, warmup=50)
        merges = [e for e in obs.events if e.event == "merge_removal"]
        self.assertGreater(len(merges), 0)
        live = set(obs.ids_in_order())
        for e in merges:
            self.assertNotIn(e.rule_id, live)
            self.assertIsNotNone(e.related_id)
            self.assertLess(e.related_id, e.rule_id)    # older rule keeps its ID

    def test_change_outside_step_raises(self):
        m = make_model(max_rules=2)
        RuleObserver(m)
        with self.assertRaises(RuntimeError):
            m._create_rule(np.zeros(3), 0, sigma=0.5)


class TestStreamInvariants(unittest.TestCase):
    CONFIGS = [dict(max_rules=3), dict(max_rules=5), dict(max_rules=10), dict(max_rules=None)]

    def test_accounting_and_ids(self):
        for cfg in self.CONFIGS:
            with self.subTest(**cfg):
                m = make_model(**cfg)
                obs, _ = run_stream(m)                   # end_step asserts the identity each step
                created = [e.rule_id for e in obs.events if e.event in CREATION_TYPES]
                self.assertEqual(created, sorted(set(created)))          # unique, increasing
                self.assertEqual(len(created), obs.churn_summary()["n_rules_ever"])
                removed = [e.rule_id for e in obs.events if e.event in REMOVAL_TYPES]
                self.assertEqual(len(removed), len(set(removed)))        # removed at most once
                self.assertEqual(len(m.rules), len(created) - len(removed))
                ids = obs.ids_in_order()
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(ids).isdisjoint(removed))
                last = obs.steps[-1]
                self.assertEqual(last.ids_after, ";".join(map(str, ids)))

    def test_warmup_excluded_from_churn(self):
        m = make_model(max_rules=5)
        obs, _ = run_stream(m, n=1200, warmup=200)
        s = obs.churn_summary()
        self.assertEqual(s["n_scored"], 1000)
        scored = [e for e in obs.events if e.t >= 200]
        self.assertEqual(s["creations"] + s["removals"],
                         sum(e.event in CREATION_TYPES for e in scored)
                         + sum(e.event in REMOVAL_TYPES for e in scored))
        self.assertTrue(any(e.t < 200 for e in obs.events))   # warm-up events still logged


class TestNoSideEffects(unittest.TestCase):
    """Light parity check; the full per-step state comparison is commit 2."""

    def test_predictions_and_final_state_match(self):
        rng = np.random.default_rng(1)
        X = rng.random((1500, 3))
        y = (X[:, 1] > 0.5).astype(int)

        def run(observe):
            m = make_model(max_rules=5)
            obs = RuleObserver(m, warmup=0) if observe else None
            preds = []
            for t in range(len(y)):
                preds.append(int(m.predict(X[t:t + 1])[0]))
                if obs:
                    obs.begin_step(t)
                m.partial_fit(X[t:t + 1], y[t:t + 1])
                if obs:
                    obs.end_step()
            return m, preds

        m0, p0 = run(False)
        m1, p1 = run(True)
        self.assertEqual(p0, p1)
        self.assertEqual(len(m0.rules), len(m1.rules))
        for a, b in zip(m0.rules, m1.rules):
            for f in ("center", "w", "class_counts"):
                self.assertTrue(np.array_equal(getattr(a, f), getattr(b, f)))
            self.assertEqual((a.sigma, a.support), (b.sigma, b.support))
            self.assertEqual(vars(a).keys(), vars(b).keys())   # no attributes added to rules

    def test_detach(self):
        m = make_model(max_rules=2)
        obs = RuleObserver(m)
        obs.detach()
        m._create_rule(np.zeros(3), 0, sigma=0.5)              # no step open, must not raise
        self.assertEqual(obs.events, [])


class TestWrite(unittest.TestCase):
    def test_outputs(self):
        m = make_model(max_rules=5)
        obs, _ = run_stream(m, n=800)
        with tempfile.TemporaryDirectory() as d:
            paths = obs.write(d, prefix="pilot_")
            for p in paths.values():
                self.assertTrue(os.path.getsize(p) > 0)
            with open(paths["churn_summary.json"]) as f:
                self.assertEqual(json.load(f)["n_scored"], 600)


if __name__ == "__main__":
    unittest.main()
