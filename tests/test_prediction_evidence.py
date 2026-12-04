import csv
import gzip
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"
sys.path.insert(0, str(CODE))
import secondary_analysis
from verify_results import verify_predictions


class PredictionEvidenceTests(unittest.TestCase):
    root = dict(root="order1", index="1", policy="A", outcome="applied", flaw="timing")
    method = dict(cap="64", method="fixed", positives="64", negatives="64", pass_n="1",
                  fail_n="1", false_pass="0", false_fail="0", mean_written="2")

    def predictions(self):
        one = "0100000000000000"
        zero = "0000000000000000"
        return [
            dict(self.root, cap="64", method="fixed", gold=gold, pass_masks=p, fail_masks=f,
                 pass_n=int(gold == "pass"), fail_n=int(gold == "fail"), written_bytes=2)
            for gold, p, f in (("pass", one, zero), ("fail", zero, one))
        ]

    def verify(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv.gz"
            with gzip.open(path, "wt", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return verify_predictions(path, [self.root], [self.method])

    def test_both_labels_counted(self):
        self.assertEqual(self.verify(self.predictions()), 2)

    def test_wrong_manifest_field_even_when_counts_match(self):
        for field in self.root:
            rows = self.predictions()
            rows[0][field] = "other"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "root manifest"):
                self.verify(rows)

    def test_duplicate_and_missing_predictions(self):
        rows = self.predictions()
        for invalid in (rows + [rows[0]], rows[:1]):
            with self.subTest(rows=len(invalid)), self.assertRaises(ValueError):
                self.verify(invalid)

    def test_byte_estimates_match_the_recorded_report(self):
        expected = CODE / "results/diagnostics/byte_differences.csv"
        with tempfile.TemporaryDirectory() as folder, patch.object(secondary_analysis, "OUT", Path(folder)):
            secondary_analysis.cost()
            self.assertEqual((Path(folder) / expected.name).read_bytes(), expected.read_bytes())
