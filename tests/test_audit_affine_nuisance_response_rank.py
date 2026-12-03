from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_affine_nuisance_response_rank import audit


def byte_receipt(box, matrix):
    return json.dumps({"offset_bounds": box, "jacobian": matrix}).encode()


def go(box, matrix):
    raw = byte_receipt(box, matrix)
    return audit(raw, sha256(raw).hexdigest())


def direct(matrix, position):
    ((a, b), (c, d)) = [[Fraction(i)+Fraction(s)*position for i, s in row]
                        for row in matrix]
    return a*d-b*c


class AffineNuisanceResponseRankTest(unittest.TestCase):
    def test_shared_offset_excludes_even_when_entry_box_can_reach_rank_one(self):
        result = go(["-1", "1"], [[["0", "1"], ["1", "0"]], [["-1", "0"], ["0", "1"]]])
        self.assertEqual(result["determinant_bounds"], ["1", "2"])
        self.assertEqual(result["decision"], "EXCLUDED_RANK_AT_MOST_ONE")
        # Removing the shared-nuisance constraint permits x_top=1, x_bottom=-1.
        self.assertEqual(1*(-1) - 1*(-1), 0)

    def test_interior_tangent_irrational_bracket_and_singleton(self):
        tangent = [[["-1/3", "1"], ["0", "0"]], [["0", "0"], ["-1/3", "1"]]]
        got = go(["0", "1"], tangent)
        self.assertEqual(got["zero_evidence"], {"kind": "EXACT_RATIONAL_OFFSET", "offset": "1/3"})
        self.assertEqual(got["determinant_bounds"], ["0", "4/9"])
        self.assertFalse(go(["0", "0"], tangent)["zero_level_feasible"])
        self.assertTrue(go(["1/3", "1/3"], tangent)["zero_level_feasible"])
        mat = [[["0", "1"], ["1", "0"]], [["2", "0"], ["0", "1"]]]
        self.assertEqual(go(["0", "2"], mat)["zero_evidence"],
                         {"kind": "OPPOSITE_SIGNS_CONTINUITY", "negative_at": "0", "positive_at": "2"})

    def test_exact_range_against_interpolated_polynomials(self):
        rng = random.Random(34417)
        for _ in range(1300):
            matrix = [[[str(Fraction(rng.randint(-5,5), rng.randint(1,4))) for _ in range(2)]
                       for _ in range(2)] for _ in range(2)]
            x, y = sorted([Fraction(rng.randint(-7,7),rng.randint(1,5)) for _ in range(2)])
            left, right, mid = (direct(matrix, t) for t in (x,y,(x+y)/2))
            expected = [left,right]
            # Interpolate in u=(s-x)/(y-x) directly from determinant evaluations.
            bend = 2*(left+right-2*mid)
            linear = right-left-bend
            if bend:
                u = -linear/(2*bend)
                if 0 < u < 1:
                    expected.append(direct(matrix, x+u*(y-x)))
            got = go(list(map(str,(x,y))),matrix)
            self.assertEqual(got["determinant_bounds"], list(map(str,(min(expected), max(expected)))))
            self.assertEqual(got["zero_level_feasible"], min(expected)<=0<=max(expected))
            for edge, bound in zip(("minimum","maximum"), got["determinant_bounds"]):
                self.assertEqual(direct(matrix, Fraction(got["attaining_offsets"][edge])), Fraction(bound))

    def test_cli_pin_and_validation(self):
        raw = byte_receipt(["0","1"], [[["1","0"],["0","0"]],[["0","0"],["1","0"]]])
        pin = sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / "receipt.json"
            receipt.write_bytes(raw)
            path = Path(__file__).resolve().parents[1]/"tools"/"audit_affine_nuisance_response_rank.py"
            cmd = [sys.executable,str(path),str(receipt),"--expected-sha256"]
            result = subprocess.run(cmd+[pin],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)["determinant_bounds"],["1","1"])
            self.assertEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,2)
        for bad in (raw.replace(b'"0", "1"',b'"2", "1"',1),
                    raw.replace(b'"0", "1"',b'0, "1"',1),
                    b'{"offset_bounds":[],"offset_bounds":[],"jacobian":[]}'):
            with self.assertRaises(ValueError):
                audit(bad,sha256(bad).hexdigest())


if __name__ == "__main__":
    unittest.main()
