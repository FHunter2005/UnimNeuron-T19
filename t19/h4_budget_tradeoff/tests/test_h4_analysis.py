"""Scientific decision and integration checks for the H4 summary analyzer."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


from t19.h4_budget_tradeoff import h4_analysis as h4
from t19.h4_budget_tradeoff.h4_demo import demo_runs


class H4AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = h4.load_config(h4.DEFAULT_CONFIG)
        self.config_hash = h4.sha256(h4.DEFAULT_CONFIG)
        self.rows = demo_runs(self.config, self.config_hash)

    def load(self, rows, *, allow_fixture=True):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.csv"
            h4.write_csv(path, rows, h4.FIELDS)
            return h4.load_runs(path, self.config, self.config_hash, allow_fixture)[0]

    def analysis(self, rows=None):
        return h4.analyze(self.load(self.rows if rows is None else rows), self.config)

    def test_shuffled_rows_still_pair_identical_seeds(self):
        rows = list(reversed(self.rows))
        for row in rows:
            if row["stream"] == "agrawal":
                # Seed-specific offsets cancel only if the same seeds are paired.
                row["macro_f1"] += row["seed"] / 1000
        effects, _, _ = self.analysis(rows)
        differences = [r["macro_f1_gain"] for r in effects
                       if r["stream"] == "agrawal" and r["lower_budget"] == "5"]
        self.assertEqual(len(differences), 5)
        for value in differences:
            self.assertAlmostEqual(value, 0.005)

    def test_demo_criteria_and_elec2_descriptive_only(self):
        _, comparisons, assessments = self.analysis()
        self.assertEqual(assessments[0]["practical_assessment"], "supported")
        self.assertEqual(assessments[1]["practical_assessment"], "descriptive_only")
        step = next(r for r in comparisons if r["stream"] == "agrawal" and r["lower_budget"] == "5")
        self.assertTrue(step["practical_condition_met"])
        self.assertTrue(step["redundancy_increased"])
        self.assertFalse(step["churn_increased"])

    def test_missing_seed_is_incomplete_not_negative(self):
        rows = [r for r in self.rows if not (r["stream"] == "agrawal" and r["seed"] == 47
                                           and r["max_rules"] == "10")]
        effects, comparisons, assessments = self.analysis(rows)
        self.assertEqual(assessments[0]["practical_assessment"], "incomplete")
        step = next(r for r in comparisons if r["stream"] == "agrawal" and r["lower_budget"] == "5")
        self.assertEqual(step["available_seed_pairs"], 4)
        self.assertIsNone(step["practical_condition_met"])
        self.assertTrue(any(r["status"] == "missing_upper" for r in effects))

    def test_missing_redundancy_is_not_zero(self):
        row = self.rows[0]
        row["mean_redundant_pair_share"] = ""
        row["n_redundancy_blocks"] = 0
        runs = self.load(self.rows)
        self.assertIsNone(next(r for r in runs if r["stream"] == "agrawal" and r["seed"] == 7
                               and r["max_rules"] == "3")["mean_redundant_pair_share"])
        _, _, assessments = h4.analyze(runs, self.config)
        self.assertEqual(assessments[0]["practical_assessment"], "incomplete")

    def test_partial_redundancy_coverage_is_incomplete(self):
        self.rows[0]["n_redundancy_blocks"] -= 1
        _, _, assessments = self.analysis()
        self.assertEqual(assessments[0]["practical_assessment"], "incomplete")

    def test_strict_and_inclusive_boundaries_ignore_roundoff(self):
        self.assertFalse(h4.below(0.21 - 0.20, 0.01))
        self.assertTrue(h4.below(0.009, 0.01))
        self.assertTrue(h4.at_least(0.35 - 0.30, 0.05))
        self.assertFalse(h4.at_least(0.049, 0.05))

    def test_churn_needs_both_thresholds_and_handles_zero(self):
        thresholds = self.config["h4"]
        self.assertTrue(h4.churn_increased(0, 1, thresholds))
        self.assertFalse(h4.churn_increased(0, 0.5, thresholds))
        self.assertFalse(h4.churn_increased(100, 110, thresholds))
        self.assertFalse(h4.churn_increased(1, 1.5, thresholds))
        self.assertTrue(h4.churn_increased(4, 5, thresholds))

    def test_churn_threshold_uses_seed_means_not_average_percent_changes(self):
        self.config["h4"]["min_seeds_below_margin"] = 4
        for row in self.rows:
            row["mean_redundant_pair_share"] = 0.1  # Remove the other route to support.
            if row["stream"] == "agrawal":
                row["macro_f1"] = 0.7
                row["churn_per_1000"] = 100 if row["seed"] == 47 else 1
                if row["max_rules"] == "10" and row["seed"] != 47:
                    row["churn_per_1000"] = 2
        runs = self.load(self.rows)
        _, comparisons, _ = h4.analyze(runs, self.config)
        step = next(r for r in comparisons if r["stream"] == "agrawal" and r["lower_budget"] == "5")
        self.assertFalse(step["churn_increased"])
        self.assertFalse(step["practical_condition_met"])

    def test_four_seed_requirement_is_enforced(self):
        for row in self.rows:
            if row["stream"] == "agrawal" and row["max_rules"] == "10" and row["seed"] in {37, 47}:
                row["macro_f1"] = 0.71
        _, comparisons, _ = self.analysis()
        step = next(r for r in comparisons if r["stream"] == "agrawal" and r["lower_budget"] == "5")
        self.assertEqual(step["seeds_below_margin"], 3)
        self.assertFalse(step["practical_condition_met"])

    def test_no_structural_increase_does_not_support_h4(self):
        for row in self.rows:
            row["macro_f1"] = 0.7
            row["mean_redundant_pair_share"] = 0.1
            row["churn_per_1000"] = 4
        _, _, assessments = self.analysis()
        self.assertEqual(assessments[0]["practical_assessment"], "not_supported")

    def test_duplicate_run_rejected(self):
        with self.assertRaisesRegex(h4.InputError, "Duplicate run"):
            self.load(self.rows + [copy.deepcopy(self.rows[0])])

    def test_fixture_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(h4.InputError, "allow-fixture"):
            self.load(self.rows, allow_fixture=False)

    def test_mixed_fixture_and_experimental_rows_rejected(self):
        self.rows[0]["data_kind"] = "experimental"
        with self.assertRaisesRegex(h4.InputError, "do not mix"):
            self.load(self.rows)

    def test_wrong_config_hash_rejected(self):
        self.rows[0]["protocol_sha256"] = "0" * 64
        with self.assertRaisesRegex(h4.InputError, "does not match"):
            self.load(self.rows)

    def test_pilot_seed_and_elec2_replications_rejected(self):
        self.rows[0]["seed"] = 0
        with self.assertRaisesRegex(h4.InputError, "exclude pilot"):
            self.load(self.rows)
        self.rows[0]["seed"] = 7
        self.rows[-1]["seed"] = 7
        with self.assertRaisesRegex(h4.InputError, "blank seed"):
            self.load(self.rows)

    def test_nonfinite_and_out_of_range_metrics_rejected(self):
        for value in ("nan", "inf", "1.1", "-0.1"):
            with self.subTest(value=value):
                self.rows[0]["macro_f1"] = value
                with self.assertRaisesRegex(h4.InputError, "macro_f1"):
                    self.load(self.rows)

    def test_scored_counts_must_exclude_warmup(self):
        self.rows[0]["n_scored"] = 20000
        with self.assertRaisesRegex(h4.InputError, "19800"):
            self.load(self.rows)

    def test_no_w_cannot_influence_h4(self):
        no_w = copy.deepcopy(self.rows[0])
        no_w.update(variant="NO_W", macro_f1=1.0, churn_per_1000=9999)
        self.assertEqual(self.analysis(self.rows + [no_w]), self.analysis())

    def test_cli_roundtrip_marks_fixtures_and_preserves_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "runs.csv", Path(directory) / "output"
            h4.write_csv(source, self.rows, h4.FIELDS)
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "h4_analysis.py"), "--input", str(source),
                       "--output", str(output), "--allow-fixture", "--no-plots"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["metadata"]["input_is_fixture"])
            self.assertEqual(len(payload["comparisons"]), 8)
            self.assertIn("DEMONSTRATION ONLY", (output / "h4_report.md").read_text(encoding="utf-8"))
            self.assertIn("synthetic_fixture", (output / "paired_effects.csv").read_text(encoding="utf-8"))
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("not overwritten", second.stderr)


if __name__ == "__main__":
    unittest.main()
