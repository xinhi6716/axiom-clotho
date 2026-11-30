"""Planning fails closed on impossible arithmetic in an actual prepared RRAM bundle."""
import builtins
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import math
import unittest
from unittest.mock import patch

from mlworkflow import cli, contracts as c
import test_workflow_fit_budget as fixtures


class WorkflowCycleRatioTests(unittest.TestCase):
    setUp = fixtures.WorkflowFitBudgetTests.setUp
    prepare = fixtures.WorkflowFitBudgetTests.prepare

    @staticmethod
    def _invoke(argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_coherent_csv_and_checksums_cannot_hide_impossible_cycle_ratio(self):
        prepared = self.prepare("rram")
        for one_ulp in (False, True):
            with self.subTest(one_ulp=one_ulp):
                base = {name: (prepared / name).read_bytes() for name in c.INVENTORIES["prepared"]}
                changed = dict(base)
                plan_args = ["plan", "--prepared", str(prepared)]
                self.assertEqual(self._invoke(plan_args)[0], 0)
                plot = c.parse_json(changed["features/rram_windows.json"])
                device = plot["pairs"][0]["device"]
                for pair in plot["pairs"]:
                    if pair["device"] != device:
                        continue
                    old = pair["resistance_ratio"]
                    pair["resistance_ratio"] = math.nextafter(old, math.inf) if one_ulp else 2.0 * old
                    self.assertNotEqual(pair["resistance_ratio"], old)
                    pair["ratio_below_one"] = pair["resistance_ratio"] < 1
                changed["features/rram_windows.json"] = c.json_bytes(plot)
                for name in ("features/features.csv", "training.csv", "future.csv"):
                    reader = csv.DictReader(io.StringIO(changed[name].decode(), newline=""))
                    headers, rows = reader.fieldnames, list(reader)
                    if "resistance_ratio_median" not in headers:
                        continue
                    for row in rows:
                        if row["device"] == device:
                            v = float(row["resistance_ratio_median"])
                            row["resistance_ratio_median"] = repr(math.nextafter(v, math.inf) if one_ulp else 2.0 * v)
                    changed[name] = c.csv_bytes(headers, rows)
                altered = prepared.with_name("changed-adjacent" if one_ulp else "changed-double")
                c.write_bundle(altered, "prepared", changed)
                self.assertEqual(c.load_bundle(altered, "prepared")[0], changed)
                before = fixtures.snapshot(altered)
                for args in (
                    ["plan", "--prepared", str(altered)],
                    ["plan", "--prepared", str(altered), "--budget-summary"],
                    ["run", "--prepared", str(altered), "--output-dir", str(prepared.with_name("run"))],
                ):
                    with patch("builtins.__import__", wraps=builtins.__import__) as imports:
                        code, out, err = self._invoke(args)
                    self.assertEqual((code, out), (2, ""))
                    self.assertEqual(err, "error: saved RRAM cycle ratio differs from its retained HRS and LRS resistances\n")
                    self.assertFalse({"pandas", "groupbench"} & {call.args[0] for call in imports.call_args_list})
                self.assertEqual(fixtures.snapshot(altered), before)
                self.assertFalse(prepared.with_name("run").exists())


if __name__ == "__main__":
    unittest.main()
