from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_affine_box_response_rank import audit


def pack(coefs, errors, bounds):
    def matrix(entries):
        x = [list(map(str, e)) for e in entries]
        return [x[:2], x[2:]]
    return json.dumps({"offset_bounds": list(map(str, bounds)), "jacobian": matrix(coefs),
                       "entry_error_bounds": matrix(errors)}).encode()


def run(coefs, errors, bounds):
    raw = pack(coefs, errors, bounds)
    return audit(raw, sha256(raw).hexdigest())


def determinant(coefs, e, x):
    v = [q[0]+q[1]*x+err for q, err in zip(coefs, e)]
    return v[0]*v[3]-v[1]*v[2]


def via_midpoint(coefs, errors, bounds):
    """Independently recover each corner parabola in unit-interval coordinates."""
    l, r = bounds
    values = []
    for e in product(*errors):
        d0, dmid, d1 = [determinant(coefs, e, l+(r-l)*t) for t in (0, Q(1, 2), 1)]
        values.extend((d0, d1))
        A = 2*(d0+d1-2*dmid)
        B = d1-d0-A
        if A and 0 < -B/(2*A) < 1:
            values.append(d0-B*B/(4*A))
    return min(values), max(values)


class AffineBoxResponseRankTest(unittest.TestCase):
    def test_threshold_preserves_shared_calibration(self):
        coeff = [(0, 1), (1, 0), (-1, 0), (0, 1)]
        for eps, want, kind in [(Q(1, 2), "3/4", None),
                                (Q(1), "0", "EXACT_RATIONAL_CONFIGURATION"),
                                (Q(3, 2), "-5/4", "ATTAINED_BY_CONTINUOUS_SEGMENT_BETWEEN_EXTREMA")]:
            got = run(coeff, [(-eps, eps), (0, 0), (0, 0), (-eps, eps)], (-1, 1))
            self.assertEqual(got["determinant_bounds"][0], want)
            self.assertEqual(got["zero_evidence"] and got["zero_evidence"]["kind"], kind)
        neg = run([(0,0),(1,0),(1,0),(0,0)], [(0,0)]*4, (1,1))
        self.assertEqual(neg["determinant_bounds"], ["-1","-1"])
        self.assertFalse(neg["zero_level_feasible"])

    def test_exact_corners_with_interpolation_oracle(self):
        rng = random.Random(422402)
        def rat():
            return Q(rng.randrange(-6, 7), rng.randrange(1, 5))
        for _ in range(900):
            coefs = [tuple(rat() for _ in range(2)) for _ in range(4)]
            errors = [sorted((rat(), rat())) for _ in range(4)]
            bounds = sorted((rat(), rat()))
            lo, hi = via_midpoint(coefs, errors, bounds)
            got = run(coefs, errors, bounds)
            self.assertEqual(got["determinant_bounds"], list(map(str, [lo, hi])))
            self.assertIs(got["zero_level_feasible"], lo <= 0 <= hi)
            for side, expected in (("minimum", lo), ("maximum", hi)):
                w = got["extrema_witnesses"][side]
                x = Q(w["offset"])
                e = [Q(err) for row in w["entry_errors"] for err in row]
                self.assertTrue(bounds[0] <= x <= bounds[1])
                self.assertTrue(all(a <= z <= b for (a, b), z in zip(errors, e)))
                self.assertEqual(determinant(coefs, e, x), expected)

    def test_cli_validation(self):
        source = Path(__file__).resolve().parents[1] / "tools/audit_affine_box_response_rank.py"
        good = pack([(0, 0)]*4, [(0, 0)]*4, (0, 1))
        with tempfile.TemporaryDirectory() as fresh:
            file = Path(fresh) / "input.json"
            cmd = [sys.executable, str(source), str(file), "--expected-sha256"]
            file.write_bytes(good)
            ok = subprocess.run(cmd + [sha256(good).hexdigest()], capture_output=True)
            self.assertEqual(ok.returncode, 0)
            self.assertTrue(json.loads(ok.stdout)["zero_level_feasible"])
            self.assertEqual(subprocess.run(cmd + ["0"*64], capture_output=True).returncode, 2)
            for bad in (good.replace(b'"0", "1"', b'"1", "0"', 1),
                        good.replace(b'"0"', b'0', 1),
                        good.replace(b'{', b'{"offset_bounds":null,', 1),
                        pack([(0, 0)]*4, [(1, 0)]+[(0, 0)]*3, (0, 1))):
                file.write_bytes(bad)
                self.assertEqual(subprocess.run(cmd + [sha256(bad).hexdigest()],
                                                capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
