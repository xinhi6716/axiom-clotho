import itertools
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_terminal_occupation_distance import audit


def arm(rows, mode="AT_RISK_CONTROLLED"):
    return {"path": mode, "segments": [{"voltage_v": v, "duration_s": t} for v, t in rows]}


def plan(a, b, horizon=1, cap=1):
    return {"reference_plane": "dut-terminal", "horizon_s": horizon,
            "lipschitz_per_s_per_v": cap, "a": a, "b": b}


class OccupationAuditTest(unittest.TestCase):
    def test_same_coarse_bin_is_not_same_occupation(self):
        r = audit(plan(arm([("0.49", 1)]), arm([("0.51", 1)])))
        self.assertEqual(r["w1_v"], "1/50")
        self.assertEqual(r["first_hit_risk_difference_bound"], "1/50")

    def test_permutation_and_subdivision(self):
        a = arm([(2, "1/2"), (-3, "1/2")])
        b = arm([(-3, "1/4"), (2, "1/2"), (-3, "1/4")])
        self.assertEqual(audit(plan(a, b))["w1_v"], "0")

    def test_sorted_transport_independent_oracle(self):
        words = list(itertools.product(range(-1, 2), repeat=3))
        for a, b in itertools.product(words, repeat=2):
            r = audit(plan(arm([(v, 1) for v in a]), arm([(v, 1) for v in b]), 3, "1/2"))
            expected = sum(abs(x - y) for x, y in zip(sorted(a), sorted(b)))
            self.assertEqual(F(r["w1_v"]), F(expected, 3))
            self.assertEqual(F(r["integrated_hazard_difference_bound"]), F(expected, 2))
            self.assertEqual(F(r["first_hit_risk_difference_bound"]), min(1, F(expected, 2)))

    def test_no_bound_if_unverified_missing_or_wrong_horizon(self):
        good = arm([(0, 1)])
        fixtures = [(None, "MISSING_TRACE"), (arm([(0, None)]), "MISSING_VOLTAGE_OR_DURATION"),
                    (arm([(None, 1)]), "MISSING_VOLTAGE_OR_DURATION"),
                    (arm([(0, 1)], "DOWNSTREAM_FEEDBACK"), "DOWNSTREAM_FEEDBACK"),
                    (arm([(0, 1)], "UNRESOLVED"), "UNVERIFIED_AT_RISK_PATH"),
                    (arm([(0, 2)]), "HORIZON_MISMATCH")]
        for other, reason in fixtures:
            r = audit(plan(good, other))
            self.assertEqual(r["hold_reasons"], {"b": reason})
            self.assertIsNone(r["w1_v"])
        with self.assertRaises(ValueError):
            audit(plan(good, good, cap=-1))
        with self.assertRaises(ValueError):
            audit(plan(good, arm([(0, 0)])))

    def test_cli_plan_pin(self):
        raw = json.dumps(plan(arm([(0, 1)]), arm([(1, 1)]))).encode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "plan.json")
            p.write_bytes(raw)
            cmd = [sys.executable, "-m", "tools.audit_terminal_occupation_distance", str(p),
                   "--expected-plan-sha256", sha256(raw).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)["w1_v"], "1")
            p.write_bytes(raw + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
