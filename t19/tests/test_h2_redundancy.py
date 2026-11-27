"""Run from the repository root: python -m unittest discover -s t19/tests -p test_h2_redundancy.py -v"""
import copy
import os
import pickle
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "t19"))

from ENF_UnimNeuron_Safe import ENFRuleSafe, EvolvingNeuroFuzzyUnimSafe
from h2_redundancy import compare_rule_exclusion, shadow_predict_one
from rule_logger import RuleObserver


def make_model(probs=(0.9, 0.8, 0.1)):
    model = EvolvingNeuroFuzzyUnimSafe(n_features=2, n_classes=2, random_state=0)
    # Identical antecedents give equal activations, making expected scores exact.
    model.rules = [
        ENFRuleSafe(np.zeros(2), 1.0, 10, np.ones(2), np.array([p, 1-p]))
        for p in probs
    ]
    return model


class TestH2ShadowPrediction(unittest.TestCase):
    def test_hand_calculated_exclusion(self):
        model = make_model()
        result = compare_rule_exclusion(model, np.zeros(2), [10, 20, 30], 10)
        np.testing.assert_allclose(result.full.scores, [0.6, 0.4])
        np.testing.assert_allclose(result.excluded.scores, [0.45, 0.55])
        np.testing.assert_allclose(result.excluded.normalized_activations, [0.5, 0.5])
        self.assertEqual(result.excluded.included_rule_ids, (20, 30))
        self.assertAlmostEqual(result.l1_change, 0.3)
        self.assertTrue(result.prediction_changed)

    def test_exclusion_matches_independent_model_copy(self):
        model = make_model()
        for k, rid in enumerate([10, 20, 30]):
            reference = copy.deepcopy(model)
            del reference.rules[k]
            for x in [np.zeros(2), np.ones(2), np.array([0.2, 0.7])]:
                shadow = shadow_predict_one(model, x, [10, 20, 30], rid)
                self.assertEqual(shadow.prediction, int(reference.predict(x[None, :])[0]))

    def test_excluding_identical_rule_has_zero_effect(self):
        result = compare_rule_exclusion(make_model([0.9, 0.9]), np.zeros(2), [4, 8], 4)
        self.assertAlmostEqual(result.l1_change, 0.0)
        self.assertFalse(result.prediction_changed)

    def test_argmax_tie_matches_safe(self):
        model = make_model([0.5, 0.5])
        result = shadow_predict_one(model, np.zeros(2), [4, 8])
        self.assertEqual(result.prediction, int(model.predict(np.zeros((1, 2)))[0]))
        self.assertEqual(result.prediction, 0)

    def test_missing_id_and_invalid_ids_raise(self):
        model = make_model()
        with self.assertRaises(KeyError):
            shadow_predict_one(model, np.zeros(2), [10, 20, 30], 99)
        for ids in [[10, 20], [10, 10, 30]]:
            with self.assertRaises(ValueError):
                shadow_predict_one(model, np.zeros(2), ids)

    def test_invalid_observation_raises(self):
        for x in [np.zeros((1, 2)), np.zeros(3), np.array([np.nan, 0])]:
            with self.assertRaises(ValueError):
                shadow_predict_one(make_model(), x, [10, 20, 30])

    def test_empty_model_and_last_rule_exclusion_are_undefined(self):
        empty = shadow_predict_one(make_model([]), np.zeros(2), [])
        self.assertFalse(empty.defined)
        self.assertEqual(empty.prediction, 0)
        effect = compare_rule_exclusion(make_model([0.9]), np.zeros(2), [42], 42)
        self.assertEqual(effect.excluded.reason, "no_rules")
        self.assertIsNone(effect.l1_change)
        self.assertIsNone(effect.prediction_changed)

    def test_zero_activation_is_not_evidence_of_redundancy(self):
        model = make_model([0.9, 0.1])
        for rule in model.rules:
            rule.sigma = 1e-3
        effect = compare_rule_exclusion(model, np.ones(2), [4, 8], 4)
        self.assertEqual(effect.excluded.reason, "zero_activation")
        self.assertIsNone(effect.l1_change)

    def test_zero_activation_after_excluding_only_active_rule(self):
        model = make_model([0.9, 0.1])
        model.rules[1].center = np.ones(2)
        model.rules[1].sigma = 1e-3
        effect = compare_rule_exclusion(model, np.zeros(2), [4, 8], 4)
        self.assertTrue(effect.full.defined)
        self.assertFalse(effect.excluded.defined)
        self.assertIsNone(effect.prediction_changed)

    def test_multiclass_scores(self):
        model = make_model([0.9, 0.1])
        model.n_classes = 3
        model.rules[0].class_counts = np.array([6., 3., 1.])
        model.rules[1].class_counts = np.array([1., 2., 7.])
        result = shadow_predict_one(model, np.zeros(2), [4, 8], 4)
        np.testing.assert_allclose(result.scores, [0.1, 0.2, 0.7])
        self.assertEqual(result.prediction, 2)

    def test_stream_parity_and_no_state_changes_with_observer(self):
        rng = np.random.default_rng(42)
        X = rng.random((350, 2))
        y = (X[:, 0] > 0.5).astype(int)
        plain = EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=5, random_state=0)
        shadowed = EvolvingNeuroFuzzyUnimSafe(2, 2, max_rules=5, random_state=0)
        obs = RuleObserver(shadowed, warmup=200)
        for t, (x, target) in enumerate(zip(X, y)):
            if t >= 200:
                before = pickle.dumps(shadowed)
                ids = obs.ids_in_order()
                full = shadow_predict_one(shadowed, x, ids)
                self.assertEqual(full.prediction, int(shadowed.predict(x[None, :])[0]))
                self.assertEqual(full.prediction, int(plain.predict(x[None, :])[0]))
                for rid in ids:
                    effect = compare_rule_exclusion(shadowed, x, ids, rid)
                    reference = copy.copy(plain)
                    reference.rules = [r for k, r in enumerate(plain.rules) if ids[k] != rid]
                    self.assertEqual(effect.excluded.prediction, int(reference.predict(x[None, :])[0]))
                self.assertEqual(before, pickle.dumps(shadowed))
            plain.partial_fit(x[None, :], np.array([target]))
            obs.begin_step(t)
            shadowed.partial_fit(x[None, :], np.array([target]))
            obs.end_step()
        for a, b in zip(plain.rules, shadowed.rules):
            np.testing.assert_array_equal(a.center, b.center)
            np.testing.assert_array_equal(a.class_counts, b.class_counts)
            np.testing.assert_array_equal(a.w, b.w)
            self.assertEqual((a.support, a.sigma), (b.support, b.sigma))


if __name__ == "__main__":
    unittest.main()
