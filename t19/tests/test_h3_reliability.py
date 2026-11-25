import os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "t19"))

from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe  # noqa: E402
from rule_logger import RuleObserver                         # noqa: E402
from h3_reliability import H3Recorder                        # noqa: E402


def run(with_h3, n=1500, warmup=200):
    rng = np.random.default_rng(0)
    X = rng.random((n, 3))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0.5).astype(int)
    m = EvolvingNeuroFuzzyUnimSafe(n_features=3, n_classes=2, max_rules=5, random_state=0)
    obs = RuleObserver(m, warmup=warmup)
    h3 = H3Recorder(m, ids=obs.ids_in_order, warmup=warmup) if with_h3 else None
    preds = []
    for t in range(n):
        if t >= warmup:
            preds.append(int(m.predict(X[t:t + 1])[0]))
            if h3:
                h3.record(t, X[t], y[t])
        obs.begin_step(t)
        m.partial_fit(X[t:t + 1], y[t:t + 1])
        obs.end_step()
    return m, preds, h3


class TestH3(unittest.TestCase):
    def test_parity(self):
        m0, p0, _ = run(False)
        m1, p1, _ = run(True)
        self.assertEqual(p0, p1)
        for a, b in zip(m0.rules, m1.rules):
            for f in ("center", "w", "class_counts"):
                self.assertTrue(np.array_equal(getattr(a, f), getattr(b, f)))

    def test_rows(self):
        _, _, h3 = run(True)
        self.assertGreater(len(h3.step_rows), 0)
        for r in h3.step_rows:
            self.assertGreaterEqual(r.purity, 0.5)                    # 2 classes: max share >= 0.5
            self.assertEqual(r.correct, r.preferred_class == r.y)
            self.assertEqual(r.strong, r.top_norm_act >= h3.strong_min)


if __name__ == "__main__":
    unittest.main()