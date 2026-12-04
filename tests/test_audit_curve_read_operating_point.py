from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_curve_read_operating_point import evaluate


def spec(**kw):
    return dict(dict(voltage_v=1, lrs_interval_a=[1, 9], hrs_interval_a=[2, 3],
                     min_window_a=3, min_ratio=2, max_lrs_power_w=5), **kw)


class ReadPoint(unittest.TestCase):
    def test_unconstrained_overlap_does_not_imply_joint(self):
        x = evaluate(spec(max_lrs_power_w=4))
        self.assertEqual(x["status"], "IMPOSSIBLE")
        self.assertIsNone(x["feasible_witness"])

    def test_corner_witness_shared_and_closed(self):
        x = evaluate(spec())
        self.assertEqual(x["status"], "POSSIBLE")
        self.assertEqual(x["joint_feasible_lrs_range_a"], ["5", "5"])
        self.assertEqual(x["feasible_witness"], {"lrs_passive_current_a": "5",
                                                   "hrs_passive_current_a": "2"})

    def test_guaranteed_and_polarity(self):
        a = evaluate(spec(voltage_v="1/5", lrs_interval_a=[6, 7],
                          max_lrs_power_w="7/5"))
        b = evaluate(spec(voltage_v="-1/5", lrs_interval_a=[-7, -6],
                          hrs_interval_a=[-3, -2], max_lrs_power_w="7/5"))
        self.assertEqual(a["status"], "GUARANTEED")
        self.assertEqual(a["maximum_lrs_power_w"], "7/5")
        self.assertEqual(a["feasible_witness"], b["feasible_witness"])
        self.assertEqual(b["status"], a["status"])

    def test_missing_and_nonpassive(self):
        self.assertEqual(evaluate(spec(lrs_interval_a=None))["reason"],
                         "MISSING_CURRENT_SUPPORT")
        self.assertEqual(evaluate(spec(hrs_interval_a=[-1, 3]))["status"], "HOLD")

    def test_zero_hrs_uses_product_not_division(self):
        x = evaluate(spec(lrs_interval_a=[3, 3], hrs_interval_a=[0, 0]))
        self.assertEqual(x["status"], "GUARANTEED")
        self.assertEqual(x["minimum_ratio_margin_a"], "3")

    def test_bad_inputs(self):
        for bad in (spec(voltage_v=False), spec(voltage_v=0), spec(min_ratio="1/2"),
                    spec(min_window_a=0), spec(hrs_interval_a=[4, 3]),
                    spec(extra=[]), spec(max_lrs_power_w=0.7)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(bad)

    def test_cli_pinning_and_duplicate_rejection(self):
        cli = Path(__file__).resolve().parents[1] / "tools/audit_curve_read_operating_point.py"
        with TemporaryDirectory() as d:
            path = Path(d) / "spec.json"
            raw = json.dumps(spec()).encode()
            path.write_bytes(raw)
            def run(pin):
                return subprocess.run([sys.executable, str(cli), str(path),
                                       "--expected-spec-sha256", pin], capture_output=True, text=True)
            good = run(sha256(raw).hexdigest())
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["status"], "POSSIBLE")
            self.assertEqual(run("0" * 64).returncode, 2)
            raw = b'{"voltage_v":1,"voltage_v":1}'
            path.write_bytes(raw)
            bad = run(sha256(raw).hexdigest())
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate", bad.stderr.lower())


if __name__ == "__main__":
    unittest.main()
