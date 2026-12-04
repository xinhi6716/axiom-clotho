import copy
from fractions import Fraction
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_held_trigger_affine_clock import audit


def fixture(target):
    return {"modes": [{"mode": "averaged", "slope": ["1/2", "3/2"],
                       "fit": [{"id": "a", "tag": 0, "reference": [0, 0]},
                               {"id": "b", "tag": 10, "reference": [9, 11]}],
                       "held": [{"id": "c", "tag": 20, "target": target}]}]}


class HeldAffineClock(unittest.TestCase):
    def test_held_refit_would_hide_partial_overlap(self):
        h = audit(fixture([19, 21]))["modes"][0]["held"][0]
        self.assertEqual(h["predicted"], ["18", "22"])
        self.assertEqual(h["status"], "HOLD_PARTIAL_OVERLAP")
        self.assertEqual(h["min_clock"], {"slope": "9/10", "intercept": "0"})
        self.assertEqual(h["max_clock"], {"slope": "11/10", "intercept": "0"})
        self.assertEqual(audit(fixture([18, 22]))["status"], "PASS")
        self.assertEqual(audit(fixture([23, 25]))["modes"][0]["held"][0]["status"], "FAIL_DISJOINT")
        self.assertEqual(audit(fixture([22, 24]))["modes"][0]["held"][0]["status"], "HOLD_PARTIAL_OVERLAP")

    def test_modes_do_not_share_calibration_and_infeasibility_retains_held(self):
        a = fixture([18, 22])
        b = copy.deepcopy(a["modes"][0])
        b["mode"] = "start"
        b["fit"][1]["reference"] = [20, 20]
        a["modes"].append(b)
        first, second = audit(a)["modes"]
        self.assertEqual(first["held"][0]["status"], "PASS_CONTAINED")
        self.assertEqual(second["held"][0]["status"], "HOLD_INFEASIBLE_FIT")
        self.assertIsNone(second["held"][0]["predicted"])

    def test_matches_independent_polygon_boundary_oracle(self):
        # Independent halfplane oracle: directly intersect all boundary pairs.
        Q = Fraction
        for r0, r1, r2, t in product(((0, 0), (-1, 1), (2, 3)),
                                      ((2, 2), (1, 3), (0, 9)),
                                      ((3, 3), (2, 5), (6, 7)), (-2, 1, 5)):
            constraints = [(0, -1, Q(-1, 2)), (0, 1, Q(3, 2))]
            markers = []
            for j, (tag, (lo, hi)) in enumerate(zip((0, 2, 4), (r0, r1, r2))):
                constraints.extend([(-1, -tag, -lo), (1, tag, hi)])
                markers.append({"id": f"fit{j}", "tag": tag, "reference": [lo, hi]})
            vals = []
            for (a, b, c), (d, e, f) in combinations(constraints, 2):
                det = a*e-b*d
                if det:
                    intercept, slope = Q(c*e-b*f, det), Q(a*f-c*d, det)
                    if all(x*intercept+y*slope <= z for x,y,z in constraints):
                        vals.append(intercept + slope*t)
            plan = fixture([-100, 100])
            plan["modes"][0]["fit"] = markers
            plan["modes"][0]["held"][0]["tag"] = t
            held = audit(plan)["modes"][0]["held"][0]
            self.assertEqual(held["predicted"], list(map(str, (min(vals), max(vals)))) if vals else None)

    def test_invalid_overlap_and_nonpositive_drift(self):
        a = fixture([20, 20])
        a["modes"][0]["held"][0]["tag"] = 10
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(a)
        a["modes"][0]["held"][0]["tag"] = 20
        a["modes"][0]["slope"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "positive"):
            audit(a)

    def test_cli_status_and_actual_byte_pin(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "markers.json"
            raw = json.dumps(fixture([19, 21])).encode()
            p.write_bytes(raw)
            cmd = [sys.executable, "-m", "tools.audit_held_trigger_affine_clock", str(p),
                   "--expected-plan-sha256", hashlib.sha256(raw).hexdigest()]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout)["status"], "HOLD")
            p.write_bytes(raw+b" ")
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
