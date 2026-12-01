import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_rram_crossed_fold_coverage import audit_fold_coverage


def hold(devices, epochs):
    return {"held_devices": list(devices), "held_epochs": list(epochs)}


def cell(d, e):
    return {"row_id": d + e, "device_id": d, "calibration_epoch": e}


class FoldCoverageTests(unittest.TestCase):
    def setUp(self):
        self.rows = [cell(d, e) for d, e in itertools.product("ab", "xy")]
        self.diagonal = {"A": hold("a", "x"), "B": hold("b", "y")}

    def test_diagonal_covers_axes_but_leaves_both_off_diagonal_rows_untested(self):
        report = audit_fold_coverage(iter(self.rows), self.diagonal)
        self.assertFalse(report["exactly_once"])
        self.assertEqual(report["total_rows"], 4)
        self.assertEqual(report["distinct_test_rows"], 2)
        self.assertEqual(report["total_test_appearances"], 2)
        self.assertEqual(report["untested_rows"], ["ay", "bx"])
        self.assertEqual(report["repeated_test_rows"], [])
        self.assertEqual(report["test_folds_by_row"],
                         {"ax": ["A"], "ay": [], "bx": [], "by": ["B"]})
        self.assertTrue(all(set(counts.values()) == {1}
                            for counts in report["fold_partition_counts"].values()))

    def test_overlap_can_hide_under_right_appearance_total(self):
        folds = {**self.diagonal, "C": hold("a", "y"), "D": hold("a", "x")}
        report = audit_fold_coverage(self.rows, folds)
        self.assertEqual(report["total_rows"], report["total_test_appearances"])
        self.assertEqual(report["distinct_test_rows"], 3)
        self.assertEqual(report["repeated_test_rows"], ["ax"])
        self.assertEqual(report["test_folds_by_row"]["ax"], ["A", "D"])
        self.assertEqual(report["untested_rows"], ["bx"])
        self.assertFalse(report["exactly_once"])

    def test_full_grid_once_and_order_independent_even_with_an_absent_cell(self):
        rows = self.rows + [cell("c", "x")]
        folds = {r["row_id"]: hold(r["device_id"], r["calibration_epoch"]) for r in rows}
        expected = audit_fold_coverage(rows, folds)
        self.assertTrue(expected["exactly_once"])
        for shuffled in itertools.permutations(rows):
            self.assertEqual(expected,
                             audit_fold_coverage(shuffled, dict(reversed(list(folds.items())))))

    def test_bad_fold_or_outcome_column_rejected(self):
        for folds in ([1, 2], {"A": hold("a", "x")}, {**self.diagonal, " ": hold("a", "x")},
                      {**self.diagonal, "C": {"held_devices": "a", "held_epochs": ["x"]}},
                      {**self.diagonal, "C": hold("aa", "x")},
                      {**self.diagonal, "C": hold("ab", "x")}):
            with self.assertRaises(ValueError):
                audit_fold_coverage(self.rows, folds)
        with self.assertRaisesRegex(ValueError, "^A: row 2: expected exactly"):
            audit_fold_coverage([dict(self.rows[0], outcome="7"), *self.rows[1:]], self.diagonal)

    def test_cli_different_status_for_coverage_gap_and_invalid_schedule(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_rram_crossed_fold_coverage.py"
        with tempfile.TemporaryDirectory() as temp:
            csv_file, json_file = Path(temp) / "roster.csv", Path(temp) / "folds.json"
            csv_file.write_text("row_id,device_id,calibration_epoch\n" +
                                "\n".join(",".join(row.values()) for row in self.rows),
                                encoding="utf-8-sig")
            json_file.write_text(json.dumps(self.diagonal), encoding="utf-8")
            cmd = [sys.executable, str(script), str(csv_file), str(json_file)]
            diagnostic = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(diagnostic.stdout)["untested_rows"], ["ay", "bx"])
            strict = subprocess.run([*cmd, "--require-exactly-once"], capture_output=True)
            self.assertEqual(strict.returncode, 1)
            self.assertEqual(diagnostic.stdout, strict.stdout)
            json_file.write_text('{"A":{},"A":{}}', encoding="utf-8")
            invalid = subprocess.run(cmd, capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn(b"duplicate JSON key", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
