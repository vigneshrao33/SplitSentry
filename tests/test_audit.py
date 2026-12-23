import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from splitsentry.core import Record, audit, normalize, read_records


class AuditTests(unittest.TestCase):
    def test_unicode_normalization(self):
        self.assertEqual(normalize("  ＨＥＬＬＯ\tWorld "), "hello world")

    def test_exact_and_conflict(self):
        rows = [Record("train", 2, "Hello", "yes"), Record("test", 1, " HELLO ", "no")]
        report = audit(rows)
        self.assertEqual(report["counts"]["cross_split_exact_groups"], 1)
        self.assertEqual(report["counts"]["label_conflict_groups"], 1)
        self.assertEqual(report["counts"]["near_duplicate_pairs"], 0)

    def test_same_split_only(self):
        report = audit([Record("train", 1, "same", "x"), Record("train", 2, "SAME", "x")])
        self.assertEqual(report["counts"]["duplicate_groups"], 1)
        self.assertEqual(report["counts"]["cross_split_exact_groups"], 0)

    def test_near_duplicate(self):
        report = audit([Record("train", 1, "one two three four", None),
                        Record("test", 1, "one two three four five", None)])
        self.assertEqual(report["counts"]["near_duplicate_pairs"], 1)
        self.assertEqual(report["findings"]["near_duplicate_pairs"][0]["similarity"], 0.8)

    def test_blank_text(self):
        report = audit([Record("train", 1, " ", None), Record("test", 1, "", None)])
        self.assertEqual(report["counts"]["duplicate_groups"], 0)
        self.assertEqual(report["splits"]["train"]["blank_text"], 1)

    def test_limited_scan(self):
        report = audit([Record("train", 1, "hello", None), Record("test", 1, "world", None)],
                       max_comparisons=0)
        self.assertFalse(report["near_duplicate_scan"]["complete"])

    def test_finding_limit_does_not_change_count(self):
        report = audit([Record("train", 1, "same", None), Record("test", 1, "same", None)],
                       max_findings=0)
        self.assertEqual(report["counts"]["duplicate_groups"], 1)
        self.assertEqual(report["findings"]["duplicate_groups"], [])

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            audit([], threshold=0)

    def test_malformed_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.jsonl"
            path.write_text("{bad", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_records(path, "test", "text", "label")


class CliTests(unittest.TestCase):
    def test_example_and_exit_code(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-m", "splitsentry",
                                 "--split", "train=examples/train.csv",
                                 "--split", "test=examples/test.jsonl",
                                 "--fail-on-leakage"], cwd=root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["counts"]["cross_split_exact_groups"], 1)
        self.assertEqual(report["counts"]["near_duplicate_pairs"], 1)
        self.assertNotIn("delivery arrived", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
