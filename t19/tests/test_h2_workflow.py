import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ENF_UnimNeuron_Safe import ENFRuleSafe
from t19.h2_redundancy import H2Recorder, binary_metrics, select_pairs
from t19.h2_analysis import analyze_runs, exact_signed_rank_less
from t19.run_h2 import fit_warmup_scaler, load_stream, run_one
from t19.run_protocol import WarmupMinMax, build_stream, load_config


def config():
    c = json.loads((ROOT / "t19/protocol_config.json").read_text())
    c["preprocessing"]["warmup"] = 0
    c["evaluation"]["block_size"] = 4
    c["h2"]["min_joint_eligible_observations"] = 3
    return c


class FakeModel:
    """Deterministic positive activations to force a known redundant pair."""
    n_classes, n_features = 2, 1

    def __init__(self):
        self.live_ids = [10, 20, 30]
        self.rules = [ENFRuleSafe(np.zeros(1), 1, 1, np.ones(1), np.array(p))
                      for p in ([9., 1.], [9., 1.], [1., 9.])]

    def _compute_rule_activations_and_dists(self, x):
        a = x[0]
        acts = {10: a, 20: a, 30: 1-a}
        return np.array([acts[r] for r in self.live_ids]), np.zeros(len(self.rules))

    def remove(self, rid):
        k = self.live_ids.index(rid)
        self.live_ids.pop(k)
        self.rules.pop(k)


def feed(recorder, start, end, label=0):
    for t in range(start, end):
        recorder.record(t, np.array([0.4 if t % 2 == 0 else 0.6]), label)


class TestH2Workflow(unittest.TestCase):
    def test_known_pair_next_block_and_matched_control(self):
        m = FakeModel()
        rec = H2Recorder(m, lambda: m.live_ids, config())
        feed(rec, 0, 4)
        self.assertEqual(len(rec.active), 0)
        self.assertEqual(rec.rows["h2_exclusions.csv"], [])
        feed(rec, 4, 8)
        summary = rec.finish()
        self.assertEqual(summary["n_eligible_comparisons"], 2)
        self.assertEqual(summary["n_joint_diagnostic_rows"], 8)
        self.assertLess(summary["l1_effect"], 0)
        for r in rec.rows["h2_exclusions.csv"]:
            self.assertGreaterEqual(r["t"], 4)
            self.assertEqual(r["control_id"], 30)
            self.assertEqual(r["discovery_block"], 0)
            self.assertEqual(r["evaluation_block"], 1)
        for r in rec.comparisons:
            self.assertAlmostEqual(r["accuracy_effect"], r["target_accuracy"] - r["control_accuracy"])

    def test_constant_activations_report_undefined(self):
        m = FakeModel()
        rec = H2Recorder(m, lambda: m.live_ids, config())
        for t in range(8):
            rec.record(t, np.array([0.5]), 0)
        summary = rec.finish()
        self.assertEqual(summary["status"], "insufficient_contrast")
        self.assertIsNone(summary["l1_effect"])
        self.assertGreater(summary["counts"]["pairs_undefined_correlation"], 0)

    def test_controls_not_found_are_not_replaced_with_zero_effects(self):
        m = FakeModel()
        m.remove(30)
        rec = H2Recorder(m, lambda: m.live_ids, config())
        feed(rec, 0, 8)
        summary = rec.finish()
        self.assertEqual(summary["status"], "insufficient_contrast")
        self.assertEqual(summary["counts"]["insufficient_controls"], 2)
        self.assertEqual(rec.rows["h2_exclusions.csv"], [])

    def test_removed_rules_are_ineligible(self):
        m = FakeModel()
        rec = H2Recorder(m, lambda: m.live_ids, config())
        feed(rec, 0, 5)
        m.remove(30)
        feed(rec, 5, 8)
        summary = rec.finish()
        self.assertEqual(summary["n_eligible_comparisons"], 0)
        for r in rec.comparisons:
            self.assertEqual(r["n_valid"], 1)
            self.assertEqual(r["n_missing_survival"], 3)

    def test_partial_evaluation_block_never_enters_run_effect(self):
        m = FakeModel()
        rec = H2Recorder(m, lambda: m.live_ids, config())
        feed(rec, 0, 7)  # Three matched events satisfy min count but block is partial.
        summary = rec.finish()
        self.assertIsNone(summary["l1_effect"])
        self.assertTrue(all(r["status"] == "partial_evaluation_block" for r in rec.comparisons))

    def test_future_labels_do_not_select_pairs_or_controls(self):
        selections = []
        for future_label in (0, 1):
            m = FakeModel()
            rec = H2Recorder(m, lambda: m.live_ids, config())
            feed(rec, 0, 4, label=0)
            feed(rec, 4, 8, label=future_label)
            rec.finish()
            selections.append(rec.rows["h2_controls.csv"])
        self.assertEqual(selections[0], selections[1])

    def test_new_rule_cannot_use_history_before_its_birth(self):
        c = config()["h2"]
        history = [{10: (a, 0.3), 20: (a, 0.3), **({30: (1-a, 0.4)} if i else {})}
                   for i, a in enumerate([0.4, 0.6, 0.4, 0.6])]
        probs = {10: np.array([.9, .1]), 20: np.array([.9, .1]), 30: np.array([.1, .9])}
        pairs, controls = select_pairs(history, [10, 20, 30], probs, c)
        self.assertTrue(any(r["status"] == "insufficient_history" for r in pairs))
        self.assertTrue(all(r["control_id"] is None for r in controls))

    def test_tv_and_correlation_both_required(self):
        c = config()["h2"]
        history = [{10: (a, .5), 20: (a, .5)} for a in [.2, .8, .2, .8]]
        pairs, _ = select_pairs(history, [10, 20], {10: np.array([1., 0.]), 20: np.array([0., 1.])}, c)
        self.assertEqual(pairs[0]["correlation"], 1.0)
        self.assertFalse(pairs[0]["redundant"])

    def test_relative_tolerance_and_closest_control(self):
        history = []
        for a in [.2, .8, .2, .8]:
            history.append({10: (a, .24), 20: (a, .24), 30: (1-a, .25), 40: (1-a, .27)})
        probs = {10: np.array([1., 0.]), 20: np.array([1., 0.]),
                 30: np.array([0., 1.]), 40: np.array([.5, .5])}
        _, controls = select_pairs(history, [10,20,30,40], probs, config()["h2"])
        self.assertTrue(all(r["control_id"] == 30 for r in controls))
        strict = dict(config()["h2"], control_contribution_rel_tolerance=.01)
        _, controls = select_pairs(history, [10,20,30,40], probs, strict)
        self.assertTrue(all(r["control_id"] is None for r in controls))

    def test_scores_binary_f1_includes_absent_class(self):
        self.assertEqual(binary_metrics([0,0], [0,0]), {"accuracy": 1.0, "macro_f1": .5})

    def test_outputs_and_finish_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            m = FakeModel()
            rec = H2Recorder(m, lambda: m.live_ids, config(), outdir=d)
            feed(rec, 0, 8)
            result = rec.finish()
            self.assertEqual(result, rec.finish())
            for p in Path(d).glob("*.csv"):
                self.assertGreater(p.stat().st_size, 0)
            with (Path(d)/"h2_comparisons.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            with self.assertRaises(RuntimeError):
                feed(rec, 8, 9)

    def test_compact_and_detailed_recorders_have_identical_results(self):
        with tempfile.TemporaryDirectory() as d:
            summaries = []
            for detailed in (False, True):
                m = FakeModel()
                out = Path(d)/str(detailed)
                rec = H2Recorder(m, lambda: m.live_ids, config(), outdir=out, detailed=detailed)
                feed(rec, 0, 8)
                summaries.append(rec.finish())
            self.assertEqual(summaries[0], summaries[1])
            self.assertEqual({p.name for p in (Path(d)/"False").iterdir()}, {"h2_comparisons.csv"})
            self.assertEqual((Path(d)/"False/h2_comparisons.csv").read_bytes(),
                             (Path(d)/"True/h2_comparisons.csv").read_bytes())

    def test_compact_runner_keeps_only_summary_and_comparisons(self):
        c = config()
        c["preprocessing"]["warmup"] = 4
        X = np.random.default_rng(0).random((24, 2))
        y = (X[:, 0] > 0.5).astype(int)
        with tempfile.TemporaryDirectory() as d:
            results = []
            for detailed in (False, True):
                out = Path(d)/str(detailed)
                results.append(run_one(X, y, ["x0", "x1"], config=c, mode="pilot", variant="FULL",
                                       stream="agrawal", seed=0, outdir=out, reduced=True, detailed=detailed))
            self.assertEqual(results[0]["h2"], results[1]["h2"])
            self.assertEqual(results[0]["predictive"], results[1]["predictive"])
            self.assertTrue(results[0]["pilot_parity_passed"])
            self.assertEqual({p.name for p in (Path(d)/"False").iterdir()},
                             {"run_summary.json", "h2_comparisons.csv"})
            self.assertEqual(results[0]["reproducibility"]["configuration"], c)
            self.assertTrue((Path(d)/"True/manifest.json").is_file())
            self.assertTrue((Path(d)/"True/predictions.csv").is_file())
            analyze_runs(Path(d)/"False",c)
            self.assertFalse((Path(d)/"False/h2_seed_tests.json").exists())
            self.assertTrue((Path(d)/"False/H2_RESULTS.md").is_file())

    def test_chronological_input_is_required(self):
        m = FakeModel()
        rec = H2Recorder(m, lambda: m.live_ids, config())
        with self.assertRaises(ValueError):
            rec.record(1, np.array([0.5]), 0)

    def test_scaling_uses_only_warmup(self):
        c = config()
        c["preprocessing"]["warmup"] = 2
        X = np.array([[0., 1.], [1., 1.], [100., 1.]])
        scaled, info = fit_warmup_scaler(X, c)
        self.assertEqual(info["minimum"], [0., 1.])
        self.assertEqual(info["scale_range"], [1., 1.])
        np.testing.assert_array_equal(scaled[2], [1., 0.])

    def test_agrawal_inputs_match_protocol_runner(self):
        cfg, _ = load_config()
        seed = cfg["streams"]["agrawal"]["main_seeds"][0]
        features, labels, names = load_stream("agrawal", seed, cfg)
        ref_features, ref_labels, ref_names, _ = build_stream("agrawal", seed, cfg)
        self.assertEqual(names, ref_names)
        np.testing.assert_array_equal(features, ref_features)
        np.testing.assert_array_equal(labels, ref_labels)

        preprocessing = cfg["preprocessing"]
        warmup = preprocessing["warmup"]
        scaler = WarmupMinMax(ref_features[:warmup], preprocessing["zero_range_replacement"])
        expected, _ = scaler.transform(ref_features)
        actual, _ = fit_warmup_scaler(features, cfg)
        np.testing.assert_array_equal(actual, expected)


class TestH2SeedStatistics(unittest.TestCase):
    def test_five_negative_effects_and_all_positive(self):
        self.assertEqual(exact_signed_rank_less([-1,-2,-3,-4,-5])["p_value"], 1/32)
        self.assertEqual(exact_signed_rank_less([1,2,3,4,5])["p_value"], 1.0)

    def test_ties_and_zeros(self):
        r = exact_signed_rank_less([-1,-1,0,0,0])
        self.assertEqual(r["n_effective"], 2)
        self.assertEqual(r["p_value"], .25)
        self.assertEqual(exact_signed_rank_less([0,0])["p_value"], 1.0)

    def test_pilot_not_pooled_and_missing_main_not_imputed(self):
        c = config()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"pilot"
            folder.mkdir()
            summary = dict(mode="pilot", reduced=False, stream="agrawal", seed=0, variant="FULL", budget=5,
                           predictive={"accuracy": .5, "macro_f1": .5}, h2={"status":"ok", "counts":{},
                           "n_eligible_comparisons":1, "target_l1":.1, "control_l1":.2, "l1_effect":-.1,
                           "disagreement_effect":0., "accuracy_effect":0., "macro_f1_effect":0.})
            (folder/"run_summary.json").write_text(json.dumps(summary))
            result = analyze_runs(d, c)
            test = result["tests"][0]
            self.assertEqual(test["missing_seeds"], c["streams"]["agrawal"]["main_seeds"])
            self.assertIsNone(test["p_value"])

    def test_main_reference_test_and_exploratory_variant(self):
        c = config()
        with tempfile.TemporaryDirectory() as d:
            for variant in ["FULL", "NO_W"]:
                for seed in c["streams"]["agrawal"]["main_seeds"]:
                    folder = Path(d)/f"{variant}_{seed}"
                    folder.mkdir()
                    summary = dict(mode="main", reduced=False, stream="agrawal", seed=seed,
                                   variant=variant, budget=5, config_sha256="same_config", code_sha256="same_code",
                                   predictive={"accuracy":.5,"macro_f1":.5},
                                   h2={"status":"ok","counts":{},"n_eligible_comparisons":1,"target_l1":.1,
                                       "control_l1":.2,"l1_effect":-.1,"disagreement_effect":0.,
                                       "accuracy_effect":0.,"macro_f1_effect":0.})
                    (folder/"run_summary.json").write_text(json.dumps(summary))
            result = analyze_runs(d,c)
            self.assertEqual(result["tests"][0]["p_value"],1/32)
            self.assertTrue(result["tests"][0]["h2_supported"])
            self.assertEqual(result["tests"][1]["status"],"exploratory_descriptive_only")
            self.assertIsNone(result["tests"][1]["p_value"])
            # A seed with no eligible comparisons must block inference.
            p = Path(d)/"FULL_7"/"run_summary.json"
            r=json.loads(p.read_text())
            r["h2"]["l1_effect"]=None
            p.write_text(json.dumps(r))
            self.assertEqual(analyze_runs(d,c)["tests"][0]["status"],"insufficient_contrast")


if __name__ == "__main__":
    unittest.main()
