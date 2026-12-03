from fractions import Fraction as F
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_weighted_passive_shunt.py"
from tools.audit_weighted_passive_shunt import passive_mean_power


class WeightedPassiveShuntTest(unittest.TestCase):
    def invoke(self, **change):
        receipt = {"weighting": "DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED",
                   "pointwise_law": "EXTERNALLY_ESTABLISHED_V_EQUALS_R_I_ON_SUPPORT",
                   "resistance_ohm": "1", "current_a_range": ["-1", "1"], "mean_current_a": "0"}
        receipt.update(change)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            return subprocess.run([sys.executable, str(TOOL), str(path)], capture_output=True, text=True)

    def test_signed_support_and_bound_equality(self):
        for change, code, status in [({}, 0, "ENVELOPE_ONLY"),
                                     ({"max_mean_power_w": "1"}, 0, "GUARANTEED_WITHIN_BOUND"),
                                     ({"max_mean_power_w": "0"}, 1, "NOT_GUARANTEED_BY_DECLARED_EVIDENCE")]:
            with self.subTest(change=change):
                proc = self.invoke(**change)
                self.assertEqual(proc.returncode, code, proc.stderr)
                data = json.loads(proc.stdout)
                self.assertEqual(data["mean_power_w"], ["0", "1"])
                self.assertEqual(data["status"], status)
        proc = self.invoke(mean_current_a="0.5", max_mean_power_w="0.24")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["status"], "EVERY_COMPATIBLE_LAW_VIOLATES")
        proc = self.invoke(current_a_range=["-0.3", "-0.3"], mean_current_a="-0.3",
                           resistance_ohm="2.5", max_mean_power_w="0.225")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["mean_power_w"], ["9/40", "9/40"])

    def test_fail_closed(self):
        for change in [{"pointwise_law": "FROM_MATCHING_MARGINAL_MEANS"}, {"weighting": "MATCHING_TIMESTAMPS"},
                       {"resistance_ohm": "0"}, {"resistance_ohm": "-1"}, {"resistance_ohm": True},
                       {"mean_current_a": "2"}, {"current_a_range": ["1", "-1"]},
                       {"max_mean_power_w": "-0.1"}, {"mean_current_a": 0}, {"voltage_v_range": ["-1", "1"]}]:
            with self.subTest(change=change):
                proc = self.invoke(**change)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(proc.stdout, "")

    def test_exact_mixtures_and_attainment(self):
        for a, b in combinations_with_replacement(range(-4, 5), 2):
            low, high = F(a, 3), F(b, 3)
            for left, right in combinations_with_replacement(range(a, b + 1), 2):
                for j in range(6):
                    w = F(j, 5)
                    x, y, resistance = F(left, 3), F(right, 3), F(7, 11)
                    mu = w*x + (1-w)*y
                    lo, hi = passive_mean_power(resistance, (low, high), mu)
                    actual = resistance * (w*x*x + (1-w)*y*y)
                    self.assertLessEqual(lo, actual)
                    self.assertLessEqual(actual, hi)
                    self.assertEqual(lo, resistance*mu*mu)
                    if low < high:
                        high_weight = (mu-low)/(high-low)
                        self.assertEqual(hi, resistance*((1-high_weight)*low*low + high_weight*high*high))
                    else:
                        self.assertEqual(lo, hi)
