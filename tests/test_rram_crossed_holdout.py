import csv
import io
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.plan_rram_crossed_holdout import load_roster, plan_split


def row(i, device, epoch):
    return dict(row_id=i, device_id=device, calibration_epoch=epoch)


class CrossedHoldoutTests(unittest.TestCase):
    def test_all_four_cells_and_decimal_like_ids(self):
        rows = [row("r1", "001", "a"), row("r2", "001", "b"),
                row("r3", "1", "a"), row("r4", "1", "b")]
        expected = {"fit_pool": ["r1"], "test_double_cold": ["r4"],
                    "excluded_device_only": ["r3"], "excluded_epoch_only": ["r2"]}
        for order in itertools.permutations(rows):
            result = plan_split(order, held_devices=["1"], held_epochs=["b"])
            self.assertEqual(result["partitions"], expected)
            self.assertEqual(result["counts"], {k: 1 for k in expected})
            self.assertEqual(result["total_rows"], 4)

    def test_pair_key_control_reverses_ranking(self):
        values = {"a": -1, "b": 1}
        rows = [row(f"{d}-{e}", d, e) for d in ("d1", "d2") for e in values]
        manifest = plan_split(rows, held_devices=["d2"], held_epochs=["b"])
        by_id = {r["row_id"]: r["calibration_epoch"] for r in rows}

        def predict(ids):
            seen = {by_id[i] for i in ids}
            return values["b"] if "b" in seen else values[next(iter(seen))]

        held = manifest["partitions"]["test_double_cold"][0]
        truth = values[by_id[held]]
        pair_only = set(by_id) - {held}
        strict = manifest["partitions"]["fit_pool"]
        self.assertEqual((abs(predict(pair_only) - truth), abs(0 - truth),
                          abs(predict(strict) - truth)), (0, 1, 2))

    def test_rejects_bad_rosters_and_empty_intersection(self):
        rows = [row("1", "x", "a"), row("2", "y", "b")]
        for malformed in (rows + [rows[0]], rows + [row("3", "", "a")],
                          rows + [dict(rows[0], current="123")],
                          [row("1", "x", "a"), row("2", "y", "a"), row("3", "x", "b")]):
            with self.assertRaises(ValueError):
                plan_split(malformed, held_devices=["y"], held_epochs=["b"])
        for bad in (["missing"], ["y", "y"], [], [" y"]):
            with self.assertRaises(ValueError):
                plan_split(rows, held_devices=bad, held_epochs=["b"])
        for text in ("row_id,device_id,calibration_epoch,device_id\n",
                     "row_id,device_id,calibration_epoch,current\n"):
            with self.assertRaises(ValueError):
                load_roster(io.StringIO(text))
        with self.assertRaises(csv.Error):
            list(load_roster(io.StringIO('row_id,device_id,calibration_epoch\n1,"bad\n')))

    def test_cli_works_with_utf8_bom_and_quoted_ids(self):
        tool = Path(__file__).resolve().parents[1] / "tools/plan_rram_crossed_holdout.py"
        with tempfile.TemporaryDirectory() as directory:
            roster = Path(directory) / "roster.csv"
            roster.write_text('row_id,device_id,calibration_epoch\n"old,1",器件一,a\nnew,器件二,b\n',
                              encoding="utf-8-sig")
            command = [sys.executable, str(tool), str(roster), "--held-device", "器件二", "--held-epoch"]
            proc = subprocess.run([*command, "b"], capture_output=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["partitions"]["fit_pool"], ["old,1"])
            proc = subprocess.run([*command, "missing"], capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, b"")


if __name__ == "__main__":
    unittest.main()
