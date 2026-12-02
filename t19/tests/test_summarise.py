"""
Tests for the H1 and phase logic in t19/analysis/summarise.py.

    python t19/tests/test_summarise.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "t19"))
sys.path.insert(0, os.path.join(ROOT, "t19", "analysis"))

import summarise as sm  # noqa: E402


def steps_and_events(n=12, warmup=2, count=2):
    steps = [dict(t=str(t), scored=str(t >= warmup), n_after=str(count), ids_after="0;1") for t in range(n)]
    return steps


class TestH1Blocks(unittest.TestCase):
    def test_primary_strict_and_partial_block(self):
        steps = steps_and_events(n=12, warmup=2)            # scored t = 2..11, blocks of 4: [2-5], [6-9], partial [10-11]
        steps[7]["n_after"] = "3"                            # block 1 not constant
        events = [dict(t="3", scored="True", event="create_discarded"),
                  dict(t="4", scored="True", event="evict_prior"),
                  dict(t="7", scored="True", event="create_retained"),
                  dict(t="10", scored="True", event="evict_prior")]   # in the partial block: ignored
        blocks = sm.h1_blocks(steps, events, 2, 4, {"create_discarded", "evict_prior", "merge_removal"},
                              {"evict_prior", "merge_removal"})
        self.assertEqual([(b["t_start"], b["t_end"], b["constant"], b["primary"], b["strict"]) for b in blocks],
                         [(2, 5, True, True, True), (6, 9, False, False, False)])


class TestPhaseStructure(unittest.TestCase):
    def test_rates_and_block_assignment(self):
        # warmup 2, pre: t < 6, transition: 6 <= t < 8, post: t >= 8; scored t = 2..11
        steps = steps_and_events(n=12, warmup=2)
        events = [dict(t="1", scored="False", event="evict_prior"),       # warm-up: excluded
                  dict(t="3", scored="True", event="create_discarded"),
                  dict(t="4", scored="True", event="create_retained"),
                  dict(t="4", scored="True", event="evict_prior"),
                  dict(t="9", scored="True", event="merge_removal")]
        blocks = [dict(t_start=2, t_end=5, constant=True, primary=True, strict=True),
                  dict(t_start=6, t_end=9, constant=True, primary=True, strict=True)]   # midpoint 7 -> transition
        ps = sm.phase_structure(events, steps, blocks, 6, 8)
        self.assertEqual([ps[p]["n_obs"] for p in sm.PHASES], [4, 2, 4])
        # pre: creations 2 (discard + retained), removals 2 (discard + evict) -> 4 / 4 obs
        self.assertAlmostEqual(ps["pre"]["churn"], 1000.0)
        self.assertAlmostEqual(ps["pre"]["replacements"], 250.0)
        self.assertAlmostEqual(ps["post"]["replacements"], 250.0)
        self.assertEqual(ps["transition"]["churn"], 0.0)
        self.assertEqual([ps[p]["h1_strict_blocks"] for p in sm.PHASES], [1, 1, 0])

    def test_phase_of(self):
        self.assertEqual([sm.phase_of(t, 2000, 3000) for t in (1999, 2000, 2999, 3000)],
                         ["pre", "transition", "transition", "post"])


if __name__ == "__main__":
    unittest.main()
