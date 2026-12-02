"""
Tests for t19/survival.py and the logger's checkpoint snapshots.

    python t19/tests/test_survival.py
"""
import csv
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "t19"))
sys.path.insert(0, os.path.join(ROOT, "t19", "tests"))

import run_protocol as rp  # noqa: E402
import survival as sv  # noqa: E402
from rule_logger import RuleObserver  # noqa: E402
from test_run_protocol import fake_builder  # noqa: E402

CFG, CFG_HASH = rp.load_config()


def ev(t, kind, rid):
    return dict(t=str(t), event=kind, rule_id=str(rid))


class TestLifetimes(unittest.TestCase):
    def test_hand_case(self):
        events = [ev(0, "create_retained", 0), ev(1, "create_retained", 1),
                  ev(3, "create_retained", 2), ev(3, "evict_prior", 0),
                  ev(5, "create_discarded", 3),
                  ev(6, "create_retained", 4), ev(8, "merge_removal", 4)]
        rows = {r["rule_id"]: r for r in sv.lifetimes(events, n_steps=10, warmup=2)}
        self.assertEqual((rows[0]["lifetime"], rows[0]["end_reason"], rows[0]["censored"]), (3, "evict_prior", False))
        self.assertEqual((rows[1]["lifetime"], rows[1]["censored"]), (9, True))      # alive after step 9: 10 - 1
        self.assertEqual((rows[2]["lifetime"], rows[2]["censored"]), (7, True))
        self.assertEqual((rows[3]["lifetime"], rows[3]["end_reason"]), (0, "create_discarded"))
        self.assertEqual((rows[4]["lifetime"], rows[4]["end_reason"]), (2, "merge_removal"))
        self.assertEqual([rows[k]["born_scored"] for k in range(5)], [False, False, True, True, True])


class TestKaplanMeier(unittest.TestCase):
    def test_textbook_example(self):
        # durations 1,2,2,3,4 with the second 2 and the 4 censored:
        # S(1)=4/5, S(2)=0.8*3/4=0.6, S(3)=0.6*1/2=0.3
        t, s = sv.kaplan_meier([1, 2, 2, 3, 4], [True, True, False, True, False])
        np.testing.assert_allclose(t, [1, 2, 3])
        np.testing.assert_allclose(s, [0.8, 0.6, 0.3])
        self.assertEqual(sv.km_median(t, s), 3.0)

    def test_all_censored(self):
        t, s = sv.kaplan_meier([5, 7], [False, False])
        self.assertEqual(t.size, 0)
        self.assertIsNone(sv.km_median(t, s))


class TestCheckpointSurvival(unittest.TestCase):
    def test_hand_case(self):
        # warmup=2, block=2 -> checkpoints at t=1 (end of warm-up), t=3, t=5
        ids = {0: "0", 1: "0;1", 2: "0;1", 3: "1;2", 4: "1;2", 5: "2;3"}
        steps = [dict(t=str(t), scored=str(t >= 2), ids_after=v) for t, v in ids.items()]
        self.assertEqual(sv.checkpoint_times(steps, 2, 2), [1, 3, 5])
        cs = sv.checkpoint_survival(steps, 2, 2)
        self.assertEqual([(c["t_from"], c["t_to"], c["n_from"], c["n_survived"], c["share"]) for c in cs],
                         [(1, 3, 2, 1, 0.5), (3, 5, 2, 1, 0.5)])

    def test_checkpoint_times_match_runner(self):
        steps = [dict(t=str(t), scored=str(t >= 200), ids_after="0") for t in range(1450)]
        expected = [t for t in range(1450) if rp.is_checkpoint(t, 200, 500)]
        self.assertEqual(sv.checkpoint_times(steps, 200, 500), expected)   # [199, 699, 1199]


class TestLoggerCheckpoints(unittest.TestCase):
    def test_outputs_and_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            s = rp.run_one(CFG, CFG_HASH, stream="agrawal", seed=0, variant="FULL", budget=5,
                           outdir=d, limit=1450, stream_builder=fake_builder(n_total=1450))
            with open(os.path.join(d, "checkpoints.csv"), newline="") as f:
                cp = list(csv.DictReader(f))
            with open(os.path.join(d, "steps.csv"), newline="") as f:
                steps = list(csv.DictReader(f))
            with open(os.path.join(d, "events.csv"), newline="") as f:
                events = list(csv.DictReader(f))
            with open(os.path.join(d, "lifetimes.csv"), newline="") as f:
                life = list(csv.DictReader(f))

            # Checkpoints at t = 199, 699, 1199; each snapshot lists exactly the retained IDs.
            ids_at = {int(r["t"]): r["ids_after"] for r in steps}
            by_t = {}
            for r in cp:
                by_t.setdefault(int(r["t"]), []).append(r["rule_id"])
            self.assertEqual(sorted(by_t), [199, 699, 1199])
            for t, rids in by_t.items():
                self.assertEqual(";".join(rids), ids_at[t])
            row = cp[0]
            self.assertEqual(len(row["w"].split(";")), 4)
            self.assertTrue(0.5 <= float(row["purity"]) <= 1.0)

            # lifetimes.csv written live == recomputed from events.csv
            recomputed = sv.lifetimes(events, len(steps), 200)
            self.assertEqual(len(life), len(recomputed))
            self.assertEqual([int(r["lifetime"]) for r in life], [r["lifetime"] for r in recomputed])
            self.assertEqual(s["survival"]["n_rules_created"], len(life))

    def test_checkpoint_inside_step_raises(self):
        m = rp.make_model(CFG, 3, 5)
        obs = RuleObserver(m)
        obs.begin_step(0)
        with self.assertRaises(RuntimeError):
            obs.checkpoint(0)


if __name__ == "__main__":
    unittest.main()
