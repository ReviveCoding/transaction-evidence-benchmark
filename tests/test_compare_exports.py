import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"))
from compare_exports import CAPS, compare_case, matched_rows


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

    def test_comparison_validates_both_sets_of_counts(self):
        one, zero = "0100000000000000", "0000000000000000"
        valid = self.pair.assign(pass_masks=[zero, one], fail_masks=[one, zero],
                                 pass_n=[0, 1], fail_n=[1, 0])
        refs = {str(cap): {"ref": "baseline"} for cap in CAPS}
        blocks = {(cap, arm): valid for arm in ("candidate", "baseline") for cap in CAPS}
        records = []
        compare_case(blocks, "case", "ref", "candidate", refs, records, [])
        self.assertEqual(len(records), len(CAPS))
        for arm in ("candidate", "baseline"):
            for bad in (valid.assign(pass_n=[0, 65]), valid.assign(fail_n=[0, 0]),
                        valid.assign(pass_masks=[zero, "01"]),
                        valid.assign(fail_masks=[one, one], fail_n=[1, 1]),
                        valid.drop(columns="fail_masks")):
                changed = {**blocks, (CAPS[0], arm): bad}
                with self.subTest(arm=arm), self.assertRaises(ValueError):
                    compare_case(changed, "case", "ref", "candidate", refs, [], [])
