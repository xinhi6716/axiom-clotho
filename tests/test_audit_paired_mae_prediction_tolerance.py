import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_paired_mae_prediction_tolerance import audit

K = {"owner": "d", "anchor": "q"}


def fixture(a, b, ra, rb, y=0, key=K):
    return ({"anchors": [{**key, "radius_a": ra, "radius_b": rb}]},
            {"anchors": [{**key, "a": a, "b": b, "actual": y}]})


class PairedToleranceTest(unittest.TestCase):
    def test_grid_bounds_and_sign(self):
        for y, a, b, ra, rb in itertools.product(range(-2, 3), range(-2, 3), range(-2, 3), range(3), range(3)):
            r = audit(*fixture(a, b, ra, rb, y))
            oracle = [abs(x - y) - abs(z - y)
                      for x in range(a - ra, a + ra + 1) for z in range(b - rb, b + rb + 1)]
            self.assertEqual(r["mae_a_minus_b"], list(map(str, (min(oracle), max(oracle)))))
            if r["status"] == "A_STRICTLY_BETTER_THROUGHOUT_BOX":
                self.assertLess(max(oracle), 0)
            elif r["status"] == "B_STRICTLY_BETTER_THROUGHOUT_BOX":
                self.assertGreater(min(oracle), 0)
            else:
                self.assertLessEqual(min(oracle), 0)
                self.assertGreaterEqual(max(oracle), 0)

    def test_tie_at_boundary_and_fraction(self):
        r = audit(*fixture(0, 1, "1/4", "3/4"))
        self.assertEqual(r["nominal"], "-1")
        self.assertEqual(r["mae_a_minus_b"], ["-7/4", "0"])
        self.assertEqual(r["status"], "NO_STRICT_ORDER_CERTIFIED")

    def test_equal_owner_not_equal_row(self):
        p, r = fixture(0, 4, 0, 0)
        two = {**K, "owner": "e"}
        for key in (two, {**two, "anchor": "r"}):
            pp, rr = fixture(2, 0, 0, 0, key=key)
            p["anchors"] += pp["anchors"]
            r["anchors"] += rr["anchors"]
        self.assertEqual(audit(p, r)["mae_a_minus_b"], ["-1", "-1"])

    def test_unknown_or_impostor_not_scored(self):
        p, r = fixture(None, 1, 0, 0)
        self.assertIsNone(audit(p, r)["mae_a_minus_b"])
        r["anchors"][0]["owner"] = "another"
        result = audit(p, r)
        self.assertEqual((len(result["missing"]), len(result["unexpected"])), (1, 1))
        with self.assertRaises(ValueError):
            audit(*fixture(0, 1, -1, 0))

    def test_cli_sha_and_exact_json_decimal(self):
        p, r = fixture(0, 1, "0.1", "0.1")
        with tempfile.TemporaryDirectory() as d:
            pp, rr = (Path(d, k) for k in ("p", "r"))
            pbytes = json.dumps(p).replace('"0.1"', '0.1').encode()
            rbytes = json.dumps(r).encode()
            pp.write_bytes(pbytes)
            rr.write_bytes(rbytes)
            cmd = [sys.executable, "-m", "tools.audit_paired_mae_prediction_tolerance", str(pp), str(rr),
                   "--expected-plan-sha256", hashlib.sha256(pbytes).hexdigest(),
                   "--expected-receipt-sha256", hashlib.sha256(rbytes).hexdigest()]
            v = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(v.stdout)["mae_a_minus_b"], ["-11/10", "-4/5"])
            rr.write_bytes(rbytes + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
