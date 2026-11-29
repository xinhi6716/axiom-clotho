import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_group_split.py"
HEADER = ("chip", "address", "lane", "episode", "condition")


def cli(fit, evaluation, unit, *extra, lots=None, calibration=None):
    with tempfile.TemporaryDirectory() as directory:
        a, b = (Path(directory) / name for name in ("fit.csv", "eval.csv"))
        for path, rows in ((a, fit), (b, evaluation)):
            with path.open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerows((HEADER, *rows))
        if lots is not None:
            lot_path = Path(directory) / "lots.csv"
            lot_path.write_text("chip,lot\n" + lots)
            extra += ("--require-disjoint-lots", str(lot_path))
        if calibration is not None:
            c = Path(directory) / "calibration.csv"
            with c.open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerows((HEADER, *calibration))
            extra += ("--calibration-roster", str(c))
        return subprocess.run([sys.executable, str(TOOL), "--fit-roster", str(a),
                               "--evaluation-roster", str(b), "--disjoint-at", unit, *extra],
                              text=True, capture_output=True, check=False)


class RramGroupSplit(unittest.TestCase):
    def test_held_episodes_do_not_establish_held_physical_cells(self):
        fit = [("secret", 7, 3, "train1", "c1"), ("secret", 9, 1, "train2", "c1")]
        test = [("secret", "007", "03", "held1", "other"), ("secret", 9, 7, "held2", "other"),
                ("new", 7, 3, "held1", "other")]
        episode = cli(fit, test, "episode")
        cell = cli(fit, test, "cell")
        self.assertEqual((episode.returncode, cell.returncode), (0, 1))
        report = json.loads(cell.stdout)
        stats = report["support_by_unit"]
        for unit, shared, rows in (("chip", 1, 2), ("address", 2, 2), ("cell", 1, 1), ("episode", 0, 0)):
            self.assertEqual((stats[unit]["shared_declared_units"], stats[unit]["evaluation_rows_on_fit_unit"]),
                             (shared, rows))
        self.assertNotIn("secret", cell.stdout)
        self.assertIs(report["physical_genealogy_verified"], False)

    def test_completely_held_chip_and_duplicate_declarations(self):
        one = ("C", 7, 1, "ep1", "c")
        result = cli([one], [("D", *one[1:])], "chip")
        self.assertEqual(result.returncode, 0, result.stderr)
        duplicate = cli([one], [one, ("C", "07", "01", "ep1", "new")], "cell")
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("duplicate", duplicate.stderr)

    def test_disjoint_chip_does_not_establish_supported_condition(self):
        fit = [("A", 7, 3, "ep1", "privateNarrow"), ("A", 7, 3, "ep2", "privateNarrow"),
               ("A", 8, 1, "ep3", "wide"), ("B", 7, 3, "ep1", "wide")]
        held = [("C", 7, 3, "ep1", "privateNarrow"), ("C", 7, 4, "ep2", "privateNarrow"),
                ("C", 7, 5, "ep3", "wide"), ("C", 7, 6, "ep4", "unseen")]
        flag = "--minimum-fit-units-per-condition"
        plain = cli(fit, held, "chip")
        result = cli(fit, held, "chip", flag, "2")
        self.assertEqual((plain.returncode, result.returncode), (0, 1))
        report = json.loads(result.stdout)
        self.assertEqual(report.pop("declared_fit_condition_support"), {
            "minimum_distinct_fit_units_per_evaluation_condition": 2,
            "evaluation_declared_conditions": 3,
            "evaluation_conditions_by_distinct_fit_unit_count": {"0": 1, "1": 1, "2": 1},
            "evaluation_conditions_below_minimum": 2,
            "evaluation_rows_in_conditions_below_minimum": 3,
        })
        self.assertEqual(report, json.loads(plain.stdout))
        self.assertNotIn("privateNarrow", result.stdout)
        self.assertEqual(cli(fit, held[2:3], "chip", flag, "2").returncode, 0)
        self.assertEqual(cli(fit, held, "chip", flag, "0").returncode, 2)

    def test_holdout_chip_can_share_manufacturing_lot(self):
        fit, held = [("A", 1, 0, "early", "p")], [("B", 1, 0, "late", "p")]
        self.assertEqual(cli(fit, held, "chip").returncode, 0)
        shared = cli(fit, held, "chip", lots="A,privateLot\nB,privateLot\n")
        self.assertEqual(shared.returncode, 1, shared.stderr)
        info = json.loads(shared.stdout)["declared_lot_support"]
        self.assertEqual((info["shared_declared_lots"], info["evaluation_rows_on_fit_lot"]), (1, 1))
        self.assertNotIn("privateLot", shared.stdout)
        self.assertEqual(cli(fit, held, "chip", lots="A,M1\nB,M2\n").returncode, 0)
        for malformed in ("A,M1\n", "A,M1\nA,M2\nB,M2\n", "A,M1\nB,M2\nC,M3\n"):
            self.assertEqual(cli(fit, held, "chip", lots=malformed).returncode, 2)

    def test_held_chips_must_also_be_disjoint_from_calibration(self):
        fit = [("fit", 7, 0, "train", "p")]
        evaluation = [("privateHeld", 7, 0, "test", "p")]
        leaked = [("privateHeld", 8, 2, "calibration", "q")]
        self.assertEqual(cli(fit, evaluation, "chip").returncode, 0)
        run = cli(fit, evaluation, "chip", calibration=leaked)
        self.assertEqual(run.returncode, 1, run.stderr)
        report = json.loads(run.stdout)["declared_calibration_disjointness"]
        self.assertEqual(report["fit_vs_calibration"]["shared_units"], 0)
        self.assertEqual(report["calibration_vs_evaluation"]["shared_units"], 1)
        self.assertNotIn("privateHeld", run.stdout)
        self.assertEqual(cli(fit, evaluation, "cell", calibration=leaked).returncode, 0)
        self.assertEqual(cli(fit, evaluation, "chip", calibration=fit).returncode, 1)
        self.assertEqual(cli(fit, evaluation, "chip", calibration=[]).returncode, 2)

    def test_lot_and_calibration_options_check_all_three_rosters(self):
        fit = [("A", 1, 0, "fit", "p")]
        cal = [("B", 1, 0, "cal", "p")]
        eval_ = [("C", 1, 0, "eval", "p")]
        run = cli(fit, eval_, "chip", lots="A,X\nB,Y\nC,Y\n", calibration=cal)
        self.assertEqual(run.returncode, 1, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["declared_lot_support"]["shared_calibration_evaluation_lots"], 1)
        self.assertEqual(cli(fit, eval_, "chip", lots="A,X\nB,Y\nC,Z\n", calibration=cal).returncode, 0)
        self.assertEqual(cli(fit, eval_, "chip", lots="A,X\nC,Z\n", calibration=cal).returncode, 2)
