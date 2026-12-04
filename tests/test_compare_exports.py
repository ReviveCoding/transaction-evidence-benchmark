import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"))
from compare_exports import matched_rows


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.pair = pd.DataFrame({
            "root": ["order1", "order1"], "gold": ["fail", "pass"],
            "policy": ["A", "A"], "outcome": ["applied", "applied"], "flaw": ["timing", "timing"],
        })

    def test_opposite_labels_share_a_root_and_policy(self):
        positive, negative = matched_rows(self.pair, self.pair.copy())
        self.assertEqual(positive.tolist(), [False, True])
        self.assertEqual(negative.tolist(), [True, False])

    def test_duplicate_or_missing_partner_in_both_methods(self):
        for frame in (pd.concat([self.pair, self.pair]), self.pair.iloc[:1],
                      self.pair.assign(root=["order1", "order2"]),
                      self.pair.assign(policy=["A", "B"])):
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                matched_rows(frame, frame.copy())

    def test_different_subgroups_in_reference(self):
        with self.assertRaises(ValueError):
            matched_rows(self.pair, self.pair.assign(policy="B"))
