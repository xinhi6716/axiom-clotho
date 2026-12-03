import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_affine_minor_violation import audit


def receipt(matrix, cells, tolerance="0", bounds=("-1", "1")):
    matrix = [[list(map(str, cell)) for cell in row] for row in matrix]
    raw = json.dumps({"jacobian": matrix, "offset_bounds": list(bounds),
                      "cells": cells, "tolerance": tolerance}).encode()
    return raw, hashlib.sha256(raw).hexdigest()


class ViolationTest(unittest.TestCase):
    def test_separate_zeroes_but_positive_minimax_and_equality(self):
        # The three minors are x, 1+2x, and 1+x. True minimax is 1/2 at x=-1/2.
        jac = [[[1,0], [1,0], [1,0]], [[0,0], [0,1], [1,2]]]
        r = audit(*receipt(jac, 4, "0.49"))
        self.assertEqual((r["minimum_lower"],r["minimum_upper"]), ("1/2","1/2"))
        self.assertEqual(r["upper_witness_offset"], "-1/2")
        self.assertEqual(r["decision"], "CERTIFIED_ALL_OFFSETS_EXCEED_TOLERANCE")
        self.assertEqual(audit(*receipt(jac, 4, "1/2"))["decision"], "WITNESS_WITHIN_TOLERANCE")
        self.assertEqual(audit(*receipt(jac, 1, "1/2"))["decision"], "UNRESOLVED_AT_DECLARED_MESH")

    def test_seeded_independent_affine_envelope(self):
        rng = random.Random(20261204)
        for _ in range(800):
            # With first row all ones, minor polynomials are differences of independent lines.
            z = [(rng.randint(-4,4),rng.randint(-4,4)) for _ in range(4)]
            jac = [[[1,0]]*4, [list(x) for x in z]]
            lines = [(sgn*(c-a),sgn*(d-b)) for i,(a,b) in enumerate(z)
                     for c,d in z[i+1:] for sgn in (-1,1)]
            xs = {F(-1),F(1)}
            for i,(a,b) in enumerate(lines):
                for c,d in lines[i+1:]:
                    if b != d:
                        root = F(c-a,b-d)
                        if -1 <= root <= 1:
                            xs.add(root)
            def envelope(x):
                return max(a+b*x for a,b in lines)
            exact = min(map(envelope,xs))
            prev = (F(0),float("inf"))
            for cells in (2,8):
                r = audit(*receipt(jac,cells))
                lo, hi = F(r["minimum_lower"]),F(r["minimum_upper"])
                self.assertTrue(prev[0]<=lo<=exact<=hi<=prev[1])
                self.assertEqual(hi,envelope(F(r["upper_witness_offset"])))
                prev = (lo,hi)

    def test_quadratic_vertex_and_cli_byte_pin(self):
        jac = [[[0,1], [1,0]], [[-1,0], [0,1]]]  # determinant = 1+x²
        raw,pin = receipt(jac, 2, "0.99")
        out = audit(raw,pin)
        self.assertEqual((out["minimum_lower"],out["minimum_upper"]), ("1","1"))
        bad,_ = receipt(jac, 0)
        with self.assertRaises(ValueError):
            audit(bad,hashlib.sha256(bad).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"receipt.json"
            p.write_bytes(raw)
            entry = Path(__file__).resolve().parents[1]/"tools"/"audit_affine_minor_violation.py"
            call = [sys.executable,str(entry),str(p),"--expected-sha256",pin]
            self.assertEqual(subprocess.run(call,capture_output=True,check=True).returncode,0)
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(call,capture_output=True).returncode,2)


if __name__ == "__main__":
    unittest.main()
