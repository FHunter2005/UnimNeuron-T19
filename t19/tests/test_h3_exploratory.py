from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h3_exploratory import by_budget, collect, summarise_run


class TestH3Exploratory(unittest.TestCase):
    def test_dominance_and_recorded_strong_events(self):
        with TemporaryDirectory() as output:
            run = Path(output) / "agrawal" / "FULL_b5_s7"
            run.mkdir(parents=True)
            steps = run / "h3_steps.csv"
            steps.write_text("top_norm_act,n_rules,strong\n0.5,2,False\n0.6,3,True\n0.25,4,False\n",
                             encoding="utf-8")
            summary = summarise_run(steps)
            self.assertEqual(summary["n_scored"], 3)
            self.assertEqual(summary["n_strong"], 1)
            self.assertEqual(summary["n_above_threshold"], 2)
            self.assertAlmostEqual(summary["dominance_median"], 1.0)
            self.assertAlmostEqual(summary["dominance_max"], 1.8)

            per_run = collect(output, threshold=0.55)
            self.assertEqual(per_run.iloc[0]["n_above_threshold"], 1)
            grouped = by_budget(per_run).iloc[0]
            self.assertEqual(grouped["budget"], "5")
            self.assertEqual(grouped["n_strong"], 1)
            self.assertAlmostEqual(grouped["dominance_median"], 1.0)
