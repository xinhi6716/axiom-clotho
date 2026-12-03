from fractions import Fraction as F
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools import audit_mixed_voltage_energy_enclosure as outer
from tools import audit_paired_voltage_slew_energy as sharp


def trace(rows, cap=10):
    return {"samples": [list(row) for row in rows], "max_adjacent_gap_s": cap}


def arm(v, i=((0, 0), (2, 0)), igap=10, vgap=10):
    return {"voltage": trace(v, vgap), "current": trace(i, igap)}


def receipt(b, a=None, caps=(0, 1)):
    return {"time_basis": outer.dwell.BASIS, "window_s": [0, 2],
            "arm_a": a if a is not None else arm(((0, 0), (2, 0))),
            "arm_b": b, "slope_caps_a_per_s": list(caps)}


def audit(r):
    return outer.audit(r, expected_policy_sha256=outer.policy_sha256(r["slope_caps_a_per_s"]))


class MixedVoltageEnergy(unittest.TestCase):
    def test_nonsharp_enclosure_vs_known_sharp_counterexample(self):
        # V=1-t, anchors zero and k=1. The pointwise extremal sign switches
        # at t=1 and cannot jump from +1 to -1. By antisymmetrizing feasible
        # I(t), one loses no energy and I(1)=0, so the true max is the sum
        # of two signed half-tent energies, 1/8+1/8. We do NOT add an anchor.
        r = receipt(arm(((0, 1), (2, -1))))
        self.assertEqual(sharp.audit(r, expected_policy_sha256=outer.policy_sha256([0, 1]))
                         ["status"], "HOLD")
        out = audit(r)
        self.assertEqual(out["bound_kind"], "POINTWISE_OUTER_NOT_CERTIFIED_SHARP")
        self.assertEqual(out["b_minus_a_signed_energy_enclosure_j"], ["-1/3", "1/3"])
        self.assertEqual(out["b_minus_a_attainable_chord_energy_j"], "0")
        self.assertTrue(F(out["b_minus_a_signed_energy_enclosure_j"][1]) > F(1,4))

    def test_sharp_parity_with_negative_voltage_and_observed_switch_anchor(self):
        r = receipt(arm(((0, 2), (1, 0), (2, -3)), ((0, -1), (1, 0), (2, 2))),
                    a=arm(((0, 0), (2, -4)), ((0, 0), (2, 1))), caps=(2, 2))
        prev = sharp.audit(r, expected_policy_sha256=outer.policy_sha256([2, 2]))
        out = audit(r)
        self.assertEqual(out["bound_kind"], "SHARP_UNDER_STATED_MODEL")
        self.assertEqual(out["b_minus_a_signed_energy_enclosure_j"],
                         prev["b_minus_a_signed_energy_bounds_j"])

    def test_zero_plateau_not_a_current_sample(self):
        b = arm(((0, 1), ("1/2", 0), ("3/2", 0), (2, -1)))
        out = audit(receipt(b))
        self.assertEqual(out["bound_kind"], "POINTWISE_OUTER_NOT_CERTIFIED_SHARP")
        self.assertEqual(out["b_minus_a_signed_energy_enclosure_j"], ["-1/12", "1/12"])

    def test_coverage_holds_even_after_mixed_interval(self):
        for b, reason in [
            (arm(((0, 1), (2, -1)), igap=1), "HOLD_ORIGINAL_CURRENT_GAP"),
            (arm(((0, 1), (2, -1)), vgap=1), "HOLD_ORIGINAL_VOLTAGE_GAP"),
            (arm(((0, 1), (2, -1)), ((0, 0), (2, 3))),
             "HOLD_ANCHORS_CONTRADICT_SLEW_CAP"),
            (arm(((-1, 1), (2, -1))), "HOLD_MISSING_EXACT_WINDOW_ANCHOR"),
            (arm(((0, 1), ("1/2", -1), (2, -1)),
                 ((0, 0), (1, 0), (2, 2))), "HOLD_ANCHORS_CONTRADICT_SLEW_CAP"),
        ]:
            out = audit(receipt(b))
            self.assertEqual(out["arms"]["arm_b"]["status"], reason)
            self.assertIsNone(out["b_minus_a_signed_energy_enclosure_j"])
            self.assertIsNone(out["b_minus_a_attainable_chord_energy_j"])

    def test_exact_fixed_grid_oracle(self):
        rng = random.Random(74621)
        # With integer anchors, |V|<=2 and k in {1,2,3}, every voltage
        # zero, voltage knot and current envelope switch is on the 1/24 grid.
        # Simpson then integrates each affine-product pair exactly.
        for case in range(450):
            k = rng.randint(1,3)
            x, y = rng.randint(-2,2), rng.randint(-2,2)
            y = max(x-2*k, min(x+2*k,y))
            ii = [(0,x), (2,y)]
            if case % 2:
                ii.insert(1, (1,rng.randint(max(x,y)-k,min(x,y)+k)))
            v = [rng.randint(-2,2) for _ in range(3)]
            b = arm(list(enumerate(v)), ii)

            def point(t):
                vv = (v[0]+t*(v[1]-v[0]) if t<=1 else v[1]+(t-1)*(v[2]-v[1]))
                lo = max(c-k*abs(t-u) for u,c in ii)
                hi = min(c+k*abs(t-u) for u,c in ii)
                return sorted((lo*vv,hi*vv))

            acc = [F(),F()]
            for j in range(48):
                p,m,q = (point(F(2*j+u,48)) for u in range(3))
                for z in range(2):
                    acc[z] += (p[z]+4*m[z]+q[z])/144
            out = audit(receipt(b, caps=(0,k)))
            self.assertEqual(list(map(F, out["b_minus_a_signed_energy_enclosure_j"])), acc)
            self.assertTrue(acc[0] <= F(out["b_minus_a_attainable_chord_energy_j"]) <= acc[1])

    def test_cli_valid_hold_and_unpinned(self):
        file = Path(__file__).resolve().parents[1]/"tools"/"audit_mixed_voltage_energy_enclosure.py"
        args = [sys.executable,str(file),"--expected-policy-sha256",outer.policy_sha256([0,1])]
        item = receipt(arm(((0, 1),(2,-1))))
        p = subprocess.run(args,input=json.dumps(item),text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout),audit(item))
        item["arm_b"]["current"]["max_adjacent_gap_s"] = 1
        p = subprocess.run(args,input=json.dumps(item),text=True,capture_output=True)
        self.assertEqual(p.returncode,1,p.stderr)
        item["slope_caps_a_per_s"] = [0,2]
        p = subprocess.run(args,input=json.dumps(item),text=True,capture_output=True)
        self.assertEqual(p.returncode,2,p.stderr)
        self.assertEqual(p.stdout,"")


if __name__ == "__main__":
    unittest.main()
