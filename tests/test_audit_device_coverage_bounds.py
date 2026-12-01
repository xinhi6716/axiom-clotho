from fractions import Fraction
from hashlib import sha256
from io import StringIO
import itertools
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from tools.audit_device_coverage_bounds import audit


PLAN = b"device,slot,prediction\nA,one,0\nA,two,0\nB,one,0\nC,one,0\n"
HEADER = "device,slot,lower,upper\n"
SHA = sha256(PLAN).hexdigest()


def bounds(rows, radius="1"):
    return audit(PLAN, SHA, StringIO(HEADER + rows), radius)


class CoverageBoundsTests(unittest.TestCase):
    def test_inclusive_fraction_and_unbounded_support(self):
        result = bounds("A,one,-0.1,0.1\nA,two,0,0\nB,one,0.10000000000000001,\n", "1/10")
        self.assertEqual(result["coverage_lower_exact"], "1/3")
        self.assertEqual(result["coverage_upper_exact"], "2/3")
        self.assertEqual(result["guaranteed_missed"], 1)
        self.assertEqual(result["unresolved"], 1)

    def test_missing_slots_retained_and_one_miss_dominates(self):
        result = bounds("A,two,2,3\nB,one,,\nC,one,-1,1\n")
        self.assertEqual(result["device_count"], 3)
        self.assertEqual(result["slot_count"], 4)
        self.assertEqual(result["guaranteed_missed"], 1)
        self.assertEqual(result["unresolved"], 1)
        self.assertEqual(result["guaranteed_covered"], 1)

    def test_every_bound_endpoint_is_attainable_exhaustive(self):
        keys = ["A,one", "A,two", "B,one", "C,one"]
        intervals = [(-2, -2), (-2, -1), (-2, 0), (-1, 1), (0, 0), (1, 2), (2, 2)]
        for case in itertools.product(intervals, repeat=len(keys)):
            rows = "".join(f"{key},{lo},{hi}\n" for key, (lo, hi) in zip(keys, case))
            result = bounds(rows)
            enumerated_counts = [
                int(abs(a) <= 1 and abs(aa) <= 1) + int(abs(b) <= 1) + int(abs(c) <= 1)
                for a, aa, b, c in itertools.product(*(range(lo, hi + 1) for lo, hi in case))
            ]
            self.assertEqual(Fraction(result["coverage_lower_exact"]), Fraction(min(enumerated_counts), 3))
            self.assertEqual(Fraction(result["coverage_upper_exact"]), Fraction(max(enumerated_counts), 3))

    def test_rejects_invalid_inputs(self):
        for rows in ("A,one,2,1\n", "A,one,nan,1\n", "x,one,0,0\n",
                     "A,one,0,0\nA,one,1,1\n", "A,one,1\n"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bounds(rows)
        for radius in ("-1/2", "1/0", "inf", "nan"):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                bounds("", radius)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit(PLAN, "0" * 64, StringIO(HEADER), "1")

    def test_direct_cli(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_device_coverage_bounds.py"
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.csv"
            supports = Path(tmp) / "supports.csv"
            plan.write_bytes(PLAN)
            supports.write_text(HEADER + "B,one,1,1\nC,one,2,\n")
            command = [sys.executable, str(script), str(plan), str(supports), "--roster-sha256", SHA, "--radius"]
            passed = subprocess.run([*command, "1"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(passed.stdout)["coverage_lower_exact"], "1/3")
            failed = subprocess.run([*command, "-1"], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(failed.stdout, "")
            self.assertIn("radius must be nonnegative", failed.stderr)


if __name__ == "__main__":
    unittest.main()
