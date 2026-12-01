from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_device_shared_offset import audit

ROSTER = "device,slot,prediction\n"
READINGS = "device,slot,reading\n"


def evaluate(rows, radius="1", low="0", high="2"):
    roster = (ROSTER + "".join(f"{d},{s},{p}\n" for d, s, p, _ in rows)).encode()
    readings = READINGS + "".join(f"{d},{s},{y}\n" for d, s, _, y in rows)
    return audit(roster, hashlib.sha256(roster).hexdigest(), io.StringIO(readings), radius, low, high)


class SharedOffsetAudit(unittest.TestCase):
    def test_tightens_lower_or_upper_without_treating_measurement_as_exact(self):
        # A covers [0,1]; B covers [1,2]. Both cover the shared closed point 1.
        result = evaluate([("A", 0, 0, 0), ("B", 0, 2, 0)])
        self.assertEqual(result["coverage_bounds_exact"], ["1/2", "1"])
        self.assertEqual(result["witness_offsets_exact"], ["0", "1"])
        # Disjoint intervals inside the permitted offset range. A scalar cannot
        # simultaneously make both devices cover even though each can cover.
        result = evaluate([("A", 0, 0, 0), ("B", 0, 2, 0)], radius=".5")
        self.assertEqual(result["coverage_bounds_exact"], ["0", "1/2"])
        self.assertEqual(result["witness_offsets_exact"], ["1", "0"])

    def test_same_device_different_slots_intersect_and_singleton_remains_closed(self):
        rows = [("01", 0, 0, 0), ("01", 1, 2, 0), ("1", 0, 1, 0), ("A", 0, 44, 0)]
        self.assertEqual(evaluate(rows)["covered_device_count_bounds"], [1, 2])
        one = evaluate(rows, low="1", high="1")
        self.assertEqual(one["coverage_bounds_exact"], ["2/3", "2/3"])
        self.assertEqual(one["witness_offsets_exact"], ["1", "1"])

    def test_exact_grid_oracle_and_extremizing_witnesses(self):
        rng = random.Random(20261202)
        for _ in range(600):
            lo = rng.randrange(-5, 4)
            hi = rng.randrange(lo, 6)
            r = rng.randrange(0, 5)
            rows = [(str(d), s, rng.randrange(-8, 9), rng.randrange(-8, 9))
                    for d in range(rng.randrange(1, 8)) for s in range(rng.randrange(1, 5))]
            def covered(offset):
                return sum(all(abs(p - y - offset) <= r for dev, _, p, y in rows if dev == d)
                           for d in {dev for dev, *_ in rows})
            # Integer input knots; every open cell has a representative on this
            # half-step grid. Compute every coverage count directly.
            expected = [covered(Fraction(k, 2)) for k in range(2 * lo, 2 * hi + 1)]
            result = evaluate(rows, str(r), str(lo), str(hi))
            witnesses = list(map(Fraction, result["witness_offsets_exact"]))
            self.assertTrue(all(lo <= x <= hi for x in witnesses))
            self.assertEqual(result["covered_device_count_bounds"], [min(expected), max(expected)])
            self.assertEqual([covered(x) for x in witnesses], [min(expected), max(expected)])

    def test_cli_fails_closed_and_preserves_frozen_keys(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            roster, readings = root / "roster.csv", root / "readings.csv"
            roster.write_bytes((ROSTER + "01,1,0\n1,1,2\n").encode())
            digest = hashlib.sha256(roster.read_bytes()).hexdigest()
            cmd = [sys.executable, str(script), str(roster), str(readings), "--roster-sha256", digest,
                   "--radius", "1", "--offset-low", "0", "--offset-high", "2"]
            readings.write_text(READINGS + "01,1,0\n1,1,0\n")
            result = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["coverage_bounds_exact"], ["1/2", "1"])
            readings.write_text(READINGS + "1,1,0\n")
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(b"readings missing", result.stderr)
