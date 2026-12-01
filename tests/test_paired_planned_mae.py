import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.paired_planned_mae import analyze

ROSTER = b"""device,slot,prediction_a,prediction_b
01,1,0,2
01,2,0,4
1,1,0,0
1,2,0,0
1,3,0,0
1,4,0,0
"""
DIGEST = hashlib.sha256(ROSTER).hexdigest()
HEADER = "device,slot,status,value,lower,upper\n"
TRUTH = """01,1,observed,0,,
01,2,missing,,,
1,1,observed,0,,
1,2,observed,0,,
1,3,observed,0,,
1,4,observed,0,,
"""


def evaluate(rows=TRUTH, margin="0"):
    return analyze(ROSTER, DIGEST, io.StringIO(HEADER + rows), margin)


class PairedPlannedMaeTests(unittest.TestCase):
    def test_frozen_device_weights_sharp_both_endpoints(self):
        report = evaluate()
        self.assertEqual(report["bounds_exact"], ["-3/2", "1/2"])
        self.assertEqual(report["decision"], "NO_CERTIFIED_ADVANTAGE")
        self.assertEqual(report["coverage"], dict(observed=5, interval=0, missing=1, undefined=0))
        self.assertEqual(set(report["device_coverage"]), {"01", "1"})
        for y, expected in (("0", "-3/2"), ("4", "1/2")):
            truth = TRUTH.replace("missing,,,", f"observed,{y},,")
            self.assertEqual(evaluate(truth)["bounds_exact"], [expected, expected])

    def test_interval_and_strict_margin(self):
        truth = TRUTH.replace("missing,,,", "interval,,0,1")
        self.assertEqual(evaluate(truth)["bounds_exact"], ["-3/2", "-1"])
        self.assertEqual(evaluate(truth, ".99")["decision"], "A_BETTER")
        self.assertEqual(evaluate(truth, "1")["decision"], "NO_CERTIFIED_ADVANTAGE")

    def test_undefined_withholds_and_retains_coverage(self):
        report = evaluate(TRUTH.replace("missing,,,", "undefined,,,"))
        self.assertIsNone(report["bounds_exact"])
        self.assertEqual(report["decision"], "ESTIMAND_UNDEFINED")
        self.assertEqual(report["device_coverage"]["01"]["planned"], 2)

    def test_explicit_one_to_one_receipt_validation(self):
        for invalid in (
            TRUTH.replace("01,2,missing,,,\n", ""),
            TRUTH + "01,2,missing,,,\n",
            TRUTH + "01,3,missing,,,\n",
            TRUTH.replace("missing,,,", "missing,0,,"),
            TRUTH.replace("missing,,,", "undefined,,0,4"),
            TRUTH.replace("missing,,,", "interval,,4,0"),
            TRUTH.replace("missing,,,", "observed,NaN,,"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate(invalid)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            analyze(ROSTER + b"\n", DIGEST, io.StringIO(HEADER + TRUTH))

    def test_outcome_order_invariant(self):
        for order in itertools.permutations(TRUTH.splitlines(keepends=True)):
            self.assertEqual(evaluate("".join(order)), evaluate())

    def test_cli_json_receipt_and_closed_failure(self):
        script = Path(__file__).resolve().parents[1] / "tools/paired_planned_mae.py"
        with tempfile.TemporaryDirectory() as tmp:
            roster, truth = Path(tmp) / "roster.csv", Path(tmp) / "truth.csv"
            roster.write_bytes(ROSTER)
            truth.write_text(HEADER + TRUTH, encoding="utf-8")
            cmd = [sys.executable, str(script), str(roster), str(truth), "--roster-sha256"]
            result = subprocess.run(cmd + [DIGEST], capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout), evaluate())
            result = subprocess.run(cmd + ["0" * 64], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(b"SHA-256 mismatch", result.stderr)


class DeviceBoundsTest(unittest.TestCase):
    def test_retains_opposing_devices_and_undefined_aggregate(self):
        roster = (b"device,slot,prediction_a,prediction_b\n"
                  b"01,1,0,2\n01,2,0,4\n1,1,3,0\n")
        digest = hashlib.sha256(roster).hexdigest()
        report = analyze(roster, digest, io.StringIO(
            "device,slot,status,value,lower,upper\n"
            "01,1,observed,0,,\n01,2,missing,,,\n1,1,observed,0,,\n"))
        self.assertEqual(report["device_bounds_exact"], {"01": ["-3", "1"], "1": ["3", "3"]})
        self.assertEqual(report["bounds_exact"], ["0", "2"])
        partial = analyze(roster, digest, io.StringIO(
            "device,slot,status,value,lower,upper\n"
            "01,1,observed,0,,\n01,2,undefined,,,\n1,1,observed,0,,\n"))
        self.assertEqual(partial["device_bounds_exact"], {"01": None, "1": ["3", "3"]})
        self.assertIsNone(partial["bounds_exact"])
