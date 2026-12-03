import json
from fractions import Fraction as F
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools.audit_paired_voltage_slew_energy import audit, policy_sha256

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_voltage_slew_energy.py"


def trace(rows, gap=4):
    return {"samples": list(map(list, rows)), "max_adjacent_gap_s": gap}


def arm(i=((0, 0), (2, 0)), v=((0, 1), (2, 1)), igap=4, vgap=4):
    return {"current": trace(i, igap), "voltage": trace(v, vgap)}


def make(a=None, b=None, caps=(1, 1), window=(0, 2)):
    return {"time_basis": "EXTERNALLY_ESTABLISHED_COMMON_CLOCK", "window_s": list(window),
            "slope_caps_a_per_s": list(caps), "arm_a": a or arm(), "arm_b": b or arm()}


def run(item):
    return audit(item, expected_policy_sha256=policy_sha256(item["slope_caps_a_per_s"]))


class VoltageSlewEnergy(unittest.TestCase):
    def test_weighted_tent_unequal_voltage_knots(self):
        # V_A = 1, V_B = 1+2t for t in [0,1], then V_B=3.
        # Upper current is the unit tent, so integrals are 1 and 8/3.
        b = arm(v=((0, 1), (1, 3), (2, 3)))
        r = run(make(b=b))
        self.assertEqual(r["arms"]["arm_a"]["signed_energy_bounds_j"], ["-1", "1"])
        self.assertEqual(r["arms"]["arm_b"]["signed_energy_bounds_j"], ["-8/3", "8/3"])
        self.assertEqual(r["b_minus_a_signed_energy_bounds_j"], ["-11/3", "11/3"])
        self.assertEqual(r["arms"]["arm_b"]["current_chord_energy_j"], "0")

    def test_sign_flip_only_at_genuine_current_anchor(self):
        v = ((0, -1), (1, 0), (2, 1))
        r = run(make(b=arm(v=v)))
        self.assertEqual(r["arms"]["arm_b"]["status"],
                         "HOLD_VOLTAGE_CHANGES_SIGN_WITHIN_CURRENT_ADJACENCY")
        self.assertIsNone(r["b_minus_a_signed_energy_bounds_j"])
        r = run(make(b=arm(i=((0, 0), (1, 1), (2, 0)), v=v)))
        self.assertEqual(r["arms"]["arm_b"]["signed_energy_bounds_j"], ["0", "0"])

    def test_zero_cap_and_strict_negative_voltage_reverse_order(self):
        b = arm(i=((0, 2), (2, 2)), v=((0, -2), (2, -3)))
        r = run(make(b=b, caps=(0, 0)))
        self.assertEqual(r["b_minus_a_signed_energy_bounds_j"], ["-10", "-10"])
        self.assertEqual(r["arms"]["arm_b"]["current_chord_energy_j"], "-10")
        self.assertEqual(run(make(b=arm(i=((0, 2), (2, 2)), v=((0, -1), (2, -1)))))
                         ["arms"]["arm_b"]["signed_energy_bounds_j"], ["-5", "-3"])

    def test_preserves_original_gaps_boundaries_and_slew(self):
        fixtures = [
            (arm(i=((0, 0), (2, 3))), "HOLD_ANCHORS_CONTRADICT_SLEW_CAP"),
            (arm(v=((0, 1), (2, 1)), vgap=1), "HOLD_ORIGINAL_VOLTAGE_GAP"),
            (arm(igap=1), "HOLD_ORIGINAL_CURRENT_GAP"),
            (arm(v=((-1, 1), (2, 1))), "HOLD_MISSING_EXACT_WINDOW_ANCHOR"),
        ]
        for a, label in fixtures:
            r = run(make(a=a))
            self.assertIsNone(r["b_minus_a_signed_energy_bounds_j"])
            self.assertEqual(r["arms"]["arm_a"]["status"], label)

    def test_exact_oracle_via_composite_simpson_on_fixed_grid(self):
        rng = random.Random(446)
        # Grid step 1/12 contains every possible cone or voltage knot:
        # slew caps 1..3, integer jumps, and integer anchor times.
        def oracle(t, i, v, cap):
            lo = max(y-cap*abs(t-x) for x, y in i)
            hi = min(y+cap*abs(t-x) for x, y in i)
            a, b = v[0] if t <= 1 else v[1], v[1] if t <= 1 else v[2]
            voltage = a[1]+(t-a[0])*(b[1]-a[1])
            return sorted((lo*voltage, hi*voltage))

        for case in range(350):
            cap = rng.randint(1, 3)
            x = rng.randint(-4, 4)
            y = x+rng.randint(-2*cap, 2*cap)
            current = [(0, x), (2, y)]
            if case % 2:
                current.insert(1, (1, rng.randint(max(x, y)-cap, min(x, y)+cap)))
            sign = rng.choice([-1, 1])
            voltage = [(t, sign*rng.randint(0, 3)) for t in range(3)]
            totals = [F(0), F(0)]
            for j in range(24):
                y0, ym, y1 = [oracle(t, current, voltage, cap)
                              for t in (F(j, 12), F(2*j+1, 24), F(j+1, 12))]
                for k in range(2):
                    totals[k] += (y0[k]+4*ym[k]+y1[k])/72
            r = run(make(a=arm(i=current, v=voltage), caps=(cap, 1)))
            self.assertEqual(list(map(F, r["arms"]["arm_a"]["signed_energy_bounds_j"])), totals)

    def test_cli_fail_closed_and_pin(self):
        data = make()
        cmd = [sys.executable, str(TOOL), "--expected-policy-sha256", policy_sha256(["1", "1"])]
        p = subprocess.run(cmd, input=json.dumps(data), text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), run(data))
        data["arm_a"]["voltage"]["max_adjacent_gap_s"] = 1
        p = subprocess.run(cmd, input=json.dumps(data), text=True, capture_output=True)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(json.loads(p.stdout)["status"], "HOLD")
        data["slope_caps_a_per_s"][0] = 2
        p = subprocess.run(cmd, input=json.dumps(data), text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("SHA-256", p.stderr)
        self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
