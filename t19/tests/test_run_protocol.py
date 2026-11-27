"""
Tests for t19/run_protocol.py. They use a fake stream, so river is not needed.

    python t19/tests/test_run_protocol.py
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

import run_protocol as rp  # noqa: E402
from rule_logger import RuleObserver  # noqa: E402

CFG, CFG_HASH = rp.load_config()
WARMUP = int(CFG["preprocessing"]["warmup"])


def fake_builder(n_total=1500, seed=0):
    def build(name, seed_, cfg, limit):
        n = limit or n_total
        rng = np.random.default_rng(seed)
        X = rng.random((n, 4)) * [100.0, 1.0, 5.0, 1.0]
        X[:WARMUP, 3] = 0.25                      # zero range during warm-up
        y = (X[:, 0] > 50).astype(int)
        return X, y, ["a", "b", "c", "d"], dict(stream=name, n=n, seed=seed_)
    return build


class TestScaling(unittest.TestCase):
    def test_fit_on_warmup_only_and_clip(self):
        Xw = np.array([[0.0, 5.0], [10.0, 5.0]])
        sc = rp.WarmupMinMax(Xw, zero_range_replacement=1.0)
        Z, clipped = sc.transform(np.array([[5.0, 5.0], [20.0, 7.0], [-10.0, 5.5]]))
        np.testing.assert_allclose(Z, [[0.5, 0.0], [1.0, 1.0], [0.0, 0.5]])
        self.assertEqual(clipped.tolist(), [[False, False], [True, True], [True, False]])
        self.assertEqual(sc.zero_range.tolist(), [False, True])


class TestMetrics(unittest.TestCase):
    def test_macro_f1(self):
        # true 0: 3 right, 1 wrong; true 1: 2 right, 2 wrong -> F1_0 = 6/9, F1_1 = 4/7
        cm = np.array([[3, 1], [2, 2]])
        self.assertAlmostEqual(rp.macro_f1(cm), (6 / 9 + 4 / 7) / 2)

    def test_macro_f1_undefined_class_is_zero(self):
        cm = np.array([[5, 0], [0, 0]])          # class 1 never true or predicted
        self.assertAlmostEqual(rp.macro_f1(cm), 0.5)


class TestPrequential(unittest.TestCase):
    def setUp(self):
        X, y, *_ = fake_builder()("agrawal", 0, CFG, None)
        sc = rp.WarmupMinMax(X[:WARMUP])
        self.X, _ = sc.transform(X)
        self.y = y

    def _run(self, no_w=False, hooks=()):
        m = rp.make_model(CFG, self.X.shape[1], 5)
        obs = RuleObserver(m, warmup=WARMUP)
        res = rp.prequential(m, obs, self.X, self.y, warmup=WARMUP, recent=500, no_w=no_w, hooks=hooks)
        return m, obs, res

    def test_warmup_not_scored_and_metrics(self):
        _, obs, res = self._run()
        rows = res["rows"]
        self.assertEqual(len(rows), len(self.y) - WARMUP)
        self.assertEqual(rows[0]["t"], WARMUP)
        self.assertEqual(len(obs.steps), len(self.y))          # warm-up steps are still learned and logged
        correct = np.array([r["correct"] for r in rows])
        self.assertAlmostEqual(rows[-1]["acc_cum"], correct.mean())
        self.assertAlmostEqual(rows[-1]["acc_recent"], correct[-500:].mean())
        self.assertAlmostEqual(rows[99]["acc_recent"], correct[:100].mean())   # window not yet full

    def test_hooks_run_before_learning_on_scored_steps(self):
        seen = []

        def hook(t, x, yt, y_hat, model, obs):
            seen.append(t)
            self.assertEqual(len(obs.steps), t)                # step t not learned yet
            self.assertEqual(len(obs.ids_in_order()), len(model.rules))

        self._run(hooks=[hook])
        self.assertEqual(seen, list(range(WARMUP, len(self.y))))

    def test_no_w(self):
        m, _, _ = self._run(no_w=True)
        for r in m.rules:
            self.assertTrue(np.all(r.w == 1.0))

    def test_matches_unlogged_loop(self):
        _, _, res = self._run()
        m = rp.make_model(CFG, self.X.shape[1], 5)
        preds = []
        for t in range(len(self.y)):
            if t >= WARMUP:
                preds.append(int(m.predict(self.X[t:t + 1])[0]))
            m.partial_fit(self.X[t:t + 1], self.y[t:t + 1])
        self.assertEqual(preds, [r["y_hat"] for r in res["rows"]])

    def test_timing_parts_are_consistent(self):
        _, _, res = self._run()
        self.assertGreaterEqual(res["observer_wrappers_s"], 0.0)
        self.assertLess(res["observer_wrappers_s"], res["t_learn_incl_wrappers"])


class TestRunOne(unittest.TestCase):
    def test_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            s = rp.run_one(CFG, CFG_HASH, stream="agrawal", seed=0, variant="FULL", budget=5,
                           outdir=d, limit=1200, stream_builder=fake_builder())
            for f in ("metrics.csv", "events.csv", "steps.csv", "churn_summary.json",
                      "summary.json", "manifest.json"):
                self.assertTrue(os.path.getsize(os.path.join(d, f)) > 0, f)
            self.assertEqual(s["n_scored"], 1200 - WARMUP)
            self.assertEqual(s["clipping"]["zero_range_features"], ["d"])
            with open(os.path.join(d, "manifest.json")) as f:
                man = json.load(f)
            self.assertFalse(man["is_protocol_run"])            # limit -> smoke test
            self.assertEqual(man["config_sha256"], CFG_HASH)


    def test_h3_recorder_attached(self):
        make = rp.h3_recorder_factory(CFG)
        if make is None:
            self.skipTest("t19/h3_reliability.py not present")
        with tempfile.TemporaryDirectory() as d:
            plain = rp.run_one(CFG, CFG_HASH, stream="agrawal", seed=0, variant="FULL", budget=5,
                               outdir=os.path.join(d, "a"), limit=800, stream_builder=fake_builder())
            with_h3 = rp.run_one(CFG, CFG_HASH, stream="agrawal", seed=0, variant="FULL", budget=5,
                                 outdir=os.path.join(d, "b"), limit=800, stream_builder=fake_builder(),
                                 recorder_factories=[make])
            self.assertTrue(os.path.getsize(os.path.join(d, "b", "h3_steps.csv")) > 0)
            self.assertEqual(plain["final"], with_h3["final"])     # diagnostics do not change the run
            self.assertEqual(with_h3["diagnostics"], ["H3Recorder"])


class TestDriftReplay(unittest.TestCase):
    def test_sigmoid_mixing(self):
        src = rp.replay_drift_source(20000, mixing_seed=0, position=2500, width=1000)
        self.assertLess(src[:1000].mean(), 0.01)
        self.assertGreater(src[4000:].mean(), 0.99)
        self.assertAlmostEqual(src[:2000].mean(), 0.0159, delta=0.006)   # analytic share for the pre phase


class TestPlan(unittest.TestCase):
    def test_run_counts(self):
        self.assertEqual(len(rp.plan("pilot", CFG)), 1)
        self.assertEqual(len(rp.plan("main", CFG)), 12)
        self.assertEqual(len(rp.plan("sweep", CFG)), 24)       # + 6 budget-5 runs reused = 30
        pilot = rp.plan("pilot", CFG)[0]
        self.assertEqual((pilot["seed"], pilot["variant"], pilot["budget"]), (0, "FULL", 5))
        self.assertIn(None, [r["budget"] for r in rp.plan("sweep", CFG)])

    def test_run_key(self):
        self.assertEqual(rp.run_key("FULL", None, None), "FULL_binf_snone")
        self.assertEqual(rp.run_key("NO_W", 5, 17), "NO_W_b5_s17")


if __name__ == "__main__":
    unittest.main()
