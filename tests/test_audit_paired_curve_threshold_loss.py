from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_paired_curve_threshold_loss import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_curve_threshold_loss.py"


def row(tol, ar, al, br, bl):
    fields = ("tolerance", "residual_a", "loading_a", "residual_b", "loading_b")
    return dict(zip(fields, map(str, (tol, ar, al, br, bl))))


def encoded(support, rows):
    raw = json.dumps({"support": [[str(a), str(b)] for a, b in support],
                      "rows": {str(i): r for i, r in enumerate(rows)}}).encode()
    return raw, sha256(raw).hexdigest()


def score(rows, x):
    return sum(int(abs(Fraction(r["residual_b"])+Fraction(r["loading_b"])*x) >
                   Fraction(r["tolerance"])) -
               int(abs(Fraction(r["residual_a"])+Fraction(r["loading_a"])*x) >
                   Fraction(r["tolerance"])) for r in rows)


class ThresholdMissTest(unittest.TestCase):
    def test_sign_changes_without_attained_tie(self):
        r = audit(*encoded([(-2, -1), (1, 2)], [row(1, 1, 1, -1, 1)]))
        self.assertEqual(r["attained_margins"], [-1, 1])
        self.assertEqual(r["possible"], dict(a_strictly_lower=True, b_strictly_lower=True, tie=False))

    def test_crossing_jump_skips_tie_without_a_hole(self):
        # Duplicated A passes occur only at zero; a constant B pass moves
        # the two possible margins to -1 and +1 without attaining a tie.
        r = audit(*encoded([(-1, 1)], [row(0, 0, 1, 1, 0)]*2 + [row(0, 1, 0, 0, 0)]))
        self.assertEqual(r["attained_margins"], [-1, 1])
        self.assertFalse(r["possible"]["tie"])
        self.assertEqual(r["witnesses"][1],
                         {"margin": 1, "displacement": "0", "cell_kind": "CLOSED_POINT"})

    def test_witness_in_open_cell_and_singleton_band(self):
        r = audit(*encoded([(0, 2), (4, 4)], [row(0, 0, 1, 2, -1)]))
        self.assertEqual(r["attained_margins"], [-1, 0, 1])
        self.assertEqual(r["witnesses"][1],
                         {"margin": 0, "displacement": "1", "cell_kind": "OPEN_CELL"})
        self.assertEqual(audit(*encoded([(4, 4)], [row(0, 0, 1, 2, -1)]))["attained_margins"], [0])

    def test_pinned_invalid_inputs(self):
        invalid = [
            encoded([(0, 2), (2, 3)], [row(1, 1, 1, -1, 1)]),
            encoded([(0, 2)], [row(-1, 1, 1, -1, 1)]),
            encoded([(0, 2)], [row(float("inf"), 1, 1, -1, 1)]),
        ]
        for args in invalid:
            with self.assertRaises(ValueError):
                audit(*args)
        raw = b'{"rows":{},"rows":{},"support":[["0","0"]]}'
        with self.assertRaises(ValueError):
            audit(raw, sha256(raw).hexdigest())

    def test_seeded_independent_direct_evaluations(self):
        rng = random.Random(4606)
        for _ in range(750):
            bands = [(-4, -1), (1, 4)] if rng.randrange(2) else [(-4, 4)]
            rows = [row(rng.randrange(5), *[rng.randrange(-4, 5) for _ in range(4)])
                    for _ in range(rng.randrange(1, 9))]
            # Every breakpoint is a rational with denominator <=4 and integral
            # numerator. A uniform 1/24 grid hits all such points exactly and at
            # least one point inside each adjacent pair (distance >=1/12).
            grid = [Fraction(n, 24) for n in range(-96, 97)]
            expected = sorted({score(rows, x) for x in grid if any(l <= x <= h for l,h in bands)})
            r = audit(*encoded(bands, rows))
            self.assertEqual(r["attained_margins"], expected)
            for w in r["witnesses"]:
                x = Fraction(w["displacement"])
                self.assertTrue(any(l <= x <= h for l, h in bands))
                self.assertEqual(score(rows, x), w["margin"])

    def test_cli_pass_and_changed_bytes(self):
        raw, pin = encoded([(0, 1)], [row(0, 0, 0, 1, 0)])
        with TemporaryDirectory() as dirname:
            p = Path(dirname)/"receipt.json"
            p.write_bytes(raw)
            args = [sys.executable, str(FILE), str(p), "--expected-sha256", pin]
            r = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["attained_margins"], [1])
            p.write_bytes(raw+b" ")
            r = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("SHA-256", r.stderr)
            self.assertEqual(r.stdout, "")


if __name__ == "__main__":
    unittest.main()
