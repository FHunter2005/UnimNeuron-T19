"""
Tests for t19/parity.py (fake stream, no river needed).

    python t19/tests/test_parity.py
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "t19"))
sys.path.insert(0, os.path.join(ROOT, "t19", "tests"))

import parity  # noqa: E402
import run_protocol as rp  # noqa: E402
from test_run_protocol import fake_builder  # noqa: E402

CFG, CFG_HASH = rp.load_config()


def run(**kw):
    args = dict(stream="agrawal", seed=0, variant="FULL", budget=5, limit=1500,
                stream_builder=fake_builder())
    args.update(kw)
    return parity.run_parity(CFG, CFG_HASH, **args)


class TestParityPasses(unittest.TestCase):
    def test_budgets_and_variants(self):
        for variant, budget in (("FULL", 5), ("NO_W", 5), ("FULL", 3), ("FULL", None)):
            with self.subTest(variant=variant, budget=budget):
                rep = run(variant=variant, budget=budget)
                self.assertTrue(rep["checks"]["lockstep_identical"], rep["failure"])
                self.assertTrue(rep["checks"]["runner_loop_matches"])
                self.assertEqual(rep["n_state_comparisons"], 1 + 1500 + 1300)   # initial + learn + hooks
                self.assertEqual(rep["n_predictions_compared"], 1300)

    def test_merges_are_covered(self):
        # Settings that force merges, so the merge wrapper is exercised under parity.
        cfg = {**CFG, "model": {**CFG["model"], "hyperparameters": {
            **CFG["model"]["hyperparameters"], "min_rules_for_merge": 1,
            "min_support_for_merge": 1, "tau_merge": 0.0}}}
        rep = parity.run_parity(cfg, CFG_HASH, stream="agrawal", seed=0, variant="FULL", budget=None,
                                limit=800, stream_builder=fake_builder())
        self.assertTrue(rep["checks"]["lockstep_identical"], rep["failure"])

    def test_diagnosed_copy_included_when_h3_present(self):
        rep = run(limit=600)
        if rp.h3_recorder_factory(CFG) is None:
            self.skipTest("t19/h3_reliability.py not present")
        self.assertIn("diagnosed", rep["copies"])
        self.assertTrue(rep["checks"]["lockstep_identical"])


class TestParityCatchesChanges(unittest.TestCase):
    """A check that cannot fail proves nothing: tamper with the observed copy and expect a failure."""

    def test_detects_state_change(self):
        def tamper(t, x, yt, y_hat, model, obs):
            if t == 400:
                model.rules[0].support += 1

        rep = run(extra_hooks=[tamper], with_diagnostics=False)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["failure"]["t"], 400)
        self.assertEqual(rep["failure"]["copy"], "observed")
        self.assertTrue(rep["failure"]["field"].endswith(".support"))

    def test_detects_tiny_float_change(self):
        def tamper(t, x, yt, y_hat, model, obs):
            if t == 300:
                model.global_mean = model.global_mean + 1e-15

        rep = run(extra_hooks=[tamper], with_diagnostics=False)
        self.assertEqual(rep["failure"]["field"], "global_mean")

    def test_first_difference_names(self):
        m1 = rp.make_model(CFG, 3, 5)
        m2 = rp.make_model(CFG, 3, 5)
        for m in (m1, m2):
            m.partial_fit(np.array([[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]]), np.array([0, 1]))
        self.assertIsNone(parity.first_difference(parity.snapshot(m1), parity.snapshot(m2)))
        m2.rules[-1].w = m2.rules[-1].w.copy()
        m2.rules[-1].w[0] += 0.5
        self.assertEqual(parity.first_difference(parity.snapshot(m1), parity.snapshot(m2)),
                         f"rules[{len(m2.rules) - 1}].w")


class TestBaselineSource(unittest.TestCase):
    def test_safe_file_unchanged(self):
        res = parity.baseline_source_unchanged()
        if res["ok"] is None:
            self.skipTest(res.get("note"))
        self.assertTrue(res["ok"])


if __name__ == "__main__":
    unittest.main()
