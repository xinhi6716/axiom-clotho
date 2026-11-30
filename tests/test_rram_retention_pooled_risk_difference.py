import importlib.util
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_retention_stage_bounds.py"
spec = importlib.util.spec_from_file_location("audit_pooled_risk_difference", TOOL)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

# 0 = first observed ramp failure, 1 = first observed late failure,
# 2 = no observed failure in the common endpoint window.
LATENT = ((0,), (1,), (1, 2), (2,), (0, 1), (0, 2), (0, 1, 2))


def reference_arms(max_attempted, with_verified_survivors=False):
    for n in range(1, max_attempted + 1):
        for observed in combinations_with_replacement(range(len(LATENT)), n):
            configurations = tuple(product(*(LATENT[i] for i in observed)))
            observations = dict(attempted=n, ramp_failures=observed.count(0),
                                ramp_unknown=sum(observed.count(i) for i in (4, 5, 6)),
                                later_failures=observed.count(1), later_unknown=observed.count(2),
                                later_failures_with_unknown_ramp=observed.count(4),
                                later_clear_with_unknown_ramp=observed.count(5))
            modes = sorted({n - x.count(0) for x in configurations}) if with_verified_survivors else [None]
            for known in modes:
                arm = {**observations, "verified_ramp_survivors": known}
                feasible = {n - x.count(2) for x in configurations
                            if known is None or n - x.count(0) == known}
                yield arm, feasible


def interval_bounds(report):
    b = report["risk_difference_bounds"]
    return (Fraction(b["lower_numerator"], b["denominator"]),
            Fraction(b["upper_numerator"], b["denominator"]))


class PooledRiskDifferenceTests(unittest.TestCase):
    def check_reference_grid(self, arms):
        for (variant, possible_v), (comparator, possible_c) in product(arms, repeat=2):
            nv, nc = variant["attempted"], comparator["attempted"]
            for total in range(nv + nc + 1):
                joint = [(v, c) for v, c in product(possible_v, possible_c) if v + c == total]
                args = dict(variant=variant, comparator=comparator, verified_pooled_final_failures=total)
                if not joint:
                    with self.assertRaises(ValueError):
                        audit.paired_identified_bounds(**args)
                    continue
                diffs = [Fraction(v, nv) - Fraction(c, nc) for v, c in joint]
                report = audit.paired_identified_bounds(**args)
                self.assertEqual(interval_bounds(report), (min(diffs), max(diffs)))
                for endpoint, expected in zip(("at_lower_bound", "at_upper_bound"), (min(diffs), max(diffs))):
                    w = report["allocation_witnesses"][endpoint]
                    v, c = w["variant_final_failures"], w["comparator_final_failures"]
                    self.assertIn((v, c), joint)
                    self.assertEqual(Fraction(v, nv) - Fraction(c, nc), expected)

    def test_independent_integer_completions_without_survivor_totals(self):
        self.check_reference_grid(list(reference_arms(3)))

    def test_independent_integer_completions_with_each_survivor_total(self):
        self.check_reference_grid(list(reference_arms(2, with_verified_survivors=True)))

    def test_unequal_rosters_joint_total_can_identify_direction(self):
        variant = dict(attempted=3, ramp_failures=1, ramp_unknown=2,
                       later_failures=0, later_unknown=0)
        comparator = dict(attempted=5, ramp_failures=0, ramp_unknown=4,
                          later_failures=0, later_unknown=0)
        report = audit.paired_identified_bounds(
            variant=variant, comparator=comparator, verified_pooled_final_failures=2)
        self.assertEqual(interval_bounds(report), (Fraction(2, 15), Fraction(2, 3)))
        self.assertEqual(report["allocation_witnesses"], {
            "at_lower_bound": {"variant_final_failures": 1, "comparator_final_failures": 1},
            "at_upper_bound": {"variant_final_failures": 2, "comparator_final_failures": 0},
        })
        reverse = audit.paired_identified_bounds(
            variant=comparator, comparator=variant, verified_pooled_final_failures=2)
        self.assertEqual(interval_bounds(reverse), (Fraction(-2, 3), Fraction(-2, 15)))
        point = audit.paired_identified_bounds(
            variant={**variant, "verified_final_failures": 1},
            comparator=comparator, verified_pooled_final_failures=2)
        self.assertEqual(interval_bounds(point), (Fraction(2, 15), Fraction(2, 15)))

    def test_invalid_input_rejected_without_coercion(self):
        arm = dict(attempted=1, ramp_failures=0, ramp_unknown=1, later_failures=0, later_unknown=0)
        for bad in (-1, True, 1.0, "1", 3, None):
            with self.subTest(total=bad), self.assertRaises(ValueError):
                audit.paired_identified_bounds(
                    variant=arm, comparator=arm, verified_pooled_final_failures=bad)
        for bad in ({}, None, {**arm, "attempted": True}, {**arm, "typo": 1},
                    {**arm, "verified_ramp_survivors": 0, "verified_final_failures": 0}):
            with self.subTest(arm=bad), self.assertRaisesRegex(ValueError, "variant"):
                audit.paired_identified_bounds(
                    variant=bad, comparator=arm, verified_pooled_final_failures=1)

    def test_cli_signed_result_and_impossible_pooled_count(self):
        cmd = [sys.executable, str(TOOL), "paired",
               "--variant-attempted", "3", "--variant-ramp-failures", "1",
               "--variant-ramp-unknown", "2", "--variant-later-failures", "0",
               "--variant-later-unknown", "0",
               "--comparator-attempted", "5", "--comparator-ramp-failures", "0",
               "--comparator-ramp-unknown", "4", "--comparator-later-failures", "0",
               "--comparator-later-unknown", "0", "--verified-pooled-final-failures"]
        p = subprocess.run(cmd + ["2"], check=True, text=True, capture_output=True)
        self.assertEqual(interval_bounds(json.loads(p.stdout)), (Fraction(2, 15), Fraction(2, 3)))
        p = subprocess.run(cmd + ["8"], text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(p.stdout, "")
        self.assertIn("conflicts with the two arm rosters", p.stderr)
