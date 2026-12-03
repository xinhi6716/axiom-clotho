import itertools
import json
import random
import subprocess
import sys
import unittest
from fractions import Fraction

from tools.audit_local_response_rank import audit


def feature(d, h, ep=0, em=0, curvature=0):
    return dict(plus=str(d*h), minus=str(-d*h), error_plus=str(ep),
                error_minus=str(em), third_derivative_bound=str(curvature))


def level(h, x, y):
    return dict(h=str(h), features=[x, y])


class LocalResponseRank(unittest.TestCase):
    def test_cubic_false_positive_and_two_state_control(self):
        h = Fraction(1, 8)
        cubic = dict(axes=[[level(h, feature(1, h), feature(h*h, h, curvature=6))],
                           [level(h, feature(2, h), feature(8*h*h, h, curvature=48))]])
        result = audit(cubic)
        self.assertEqual(result["decision"], "UNRESOLVED_ZERO_IN_BOX")
        self.assertEqual(result["determinant_interval"], ["-1/16", "1/4"])
        linear = dict(axes=[[level(h, feature(1, h), feature(1, h))],
                            [level(h, feature(1, h), feature(-1, h))]])
        self.assertEqual(audit(linear)["determinant_interval"], ["-2", "-2"])
        self.assertEqual(audit(linear)["decision"], "CERTIFIED_RANK_TWO")

    def test_ladder_intersection_asymmetric_errors_and_conflict(self):
        a = [level(1, feature(10, 1, ep=4), feature(0, 1))]
        b = [level(1, feature(0, 1), feature(1, 1))]
        self.assertEqual(audit(dict(axes=[a, b]))["determinant_interval"], ["8", "12"])
        a.append(level(2, feature(11, 2, em=4), feature(0, 2)))
        self.assertEqual(audit(dict(axes=[a, b]))["determinant_interval"], ["10", "12"])
        a.append(level(3, feature(13, 3), feature(0, 3)))
        result = audit(dict(axes=[a, b]))
        self.assertEqual(result["decision"], "HOLD_INCONSISTENT_ENTRY_BOUNDS")
        self.assertIsNone(result["determinant_interval"])

    def test_corner_oracle(self):
        rng = random.Random(141)
        for _ in range(1000):
            centers = [rng.randrange(-4, 5) for _ in range(4)]
            radii = [rng.randrange(4) for _ in range(4)]
            f = [feature(c, 1, ep=2*r) for c, r in zip(centers, radii)]
            got = audit(dict(axes=[[level(1, f[0], f[2])], [level(1, f[1], f[3])]]))
            dets = [a*d-b*c for a, b, c, d in itertools.product(
                *((c-r, c+r) for c, r in zip(centers, radii)))]
            lo, hi = min(dets), max(dets)
            self.assertEqual(got["determinant_interval"], [str(lo), str(hi)])
            self.assertEqual(got["decision"] == "CERTIFIED_RANK_TWO", lo > 0 or hi < 0)

    def test_malformed_and_duplicate_step(self):
        clean = level(1, feature(0, 1), feature(1, 1))
        for bad in [True, 0, "0/1", "1e-3", "-1", 0.5]:
            with self.assertRaises(ValueError):
                audit(dict(axes=[[dict(clean, h=bad)], [clean]]))
        with self.assertRaises(ValueError):
            audit(dict(axes=[[clean, dict(clean, h="2/2")], [clean]]))

    def test_cli(self):
        # The direct module invocation exercises JSON input and process status.
        f = level(1, feature(1, 1), feature(1, 1))
        prefix = [sys.executable, "-m", "tools.audit_local_response_rank"]
        valid = subprocess.run(prefix, input=json.dumps(dict(axes=[[f], [f]])),
                               text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(valid.stdout)["decision"], "UNRESOLVED_ZERO_IN_BOX")
        for invalid in ['{"axes":[],"axes":[]}', "x" * 131073]:
            result = subprocess.run(prefix, input=invalid, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
