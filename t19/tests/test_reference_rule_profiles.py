from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from reference_rule_profiles import changed_counts, load_checkpoints


class TestReferenceRuleProfiles(unittest.TestCase):
    def test_orders_checkpoints_and_counts_transient_changes(self):
        rows = ["5,7,0.2,2;2,0.5", "5,9,0.8,1;3,0.5",
                "1,7,0.2,3;1,0.5", "1,9,0.8,1;3,0.5",
                "3,7,0.4,2;2,0.5", "3,9,0.8,1;3,0.5"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoints.csv"
            path.write_text("t,rule_id,center,class_counts,w\n" + "\n".join(rows), encoding="utf-8")
            initial, checkpoints, last = load_checkpoints(path, warmup=2, n_observations=6, block_size=2, budget=2)

        self.assertEqual(last, 5)
        self.assertEqual([state[7]["t"] for state in checkpoints], ["1", "3", "5"])
        self.assertEqual(changed_counts(initial, checkpoints, "center"), 1)
        self.assertEqual(changed_counts(initial, checkpoints, "class_counts"), 1)
        self.assertEqual(changed_counts(initial, checkpoints, "w"), 0)

    def test_rejects_missing_checkpoints_and_rule_replacement(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoints.csv"
            for rows, message in (("1,7\n5,7\n", "Missing or unexpected checkpoints"),
                                  ("1,7\n3,8\n5,8\n", "stable retained rule IDs")):
                with self.subTest(message=message):
                    path.write_text("t,rule_id\n" + rows, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_checkpoints(path, warmup=2, n_observations=6, block_size=2, budget=1)
