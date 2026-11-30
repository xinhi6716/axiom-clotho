import importlib.util
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_retention_stage_bounds.py"
spec = importlib.util.spec_from_file_location("audit_pooled_survivor_difference", TOOL)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

# Concrete repeated records with independent possible (ramp, later) outcomes;
# None indicates that the later stage is not in the estimated survivor risk.
PATTERNS = (
    ((1, None),), ((0, 1),), ((0, 0), (0, 1)), ((0, 0),),
    ((1, None), (0, 1)), ((1, None), (0, 0)), ((1, None), (0, 0), (0, 1)),
)


def arm(n, f, **extra):
    return dict(attempted=n, ramp_failures=0, ramp_unknown=n, later_failures=0,
                later_unknown=0, verified_final_failures=f) | extra


def limits(report):
    b = report["risk_difference_bounds"]
    if b is None:
        return None
    return (Fraction(b["lower_numerator"], b["denominator"]),
            Fraction(b["upper_numerator"], b["denominator"]))


def reference_arms(max_attempted, verified_count=False):
    for n in range(1, max_attempted + 1):
        for observed in combinations_with_replacement(range(len(PATTERNS)), n):
            known = dict(attempted=n, ramp_failures=observed.count(0),
                         ramp_unknown=sum(observed.count(i) for i in (4, 5, 6)),
                         later_failures=observed.count(1), later_unknown=observed.count(2),
                         later_failures_with_unknown_ramp=observed.count(4),
                         later_clear_with_unknown_ramp=observed.count(5))
            groups = {}
            for records in product(*(PATTERNS[i] for i in observed)):
                survivors = sum(not ramp for ramp, _ in records)
                late = sum(value == 1 for _, value in records)
                final = late + n - survivors
                key = (final, survivors if verified_count else None)
                groups.setdefault(key, set()).add((survivors, late))
            for (f, s), outcomes in groups.items():
                yield (dict(known, verified_final_failures=f, verified_ramp_survivors=s), outcomes)


class PooledSurvivorConditionalTests(unittest.TestCase):
    def run_small_roster_oracle(self, roster):
        for (v, vo), (c, co) in product(roster, repeat=2):
            for total in range(v["attempted"] + c["attempted"] + 1):
                args = dict(variant=v, comparator=c, verified_pooled_ramp_survivors=total)
                legal = {(vs, vl, cs, cl) for (vs, vl), (cs, cl) in product(vo, co)
                         if vs + cs == total}
                if not legal:
                    with self.assertRaises(ValueError):
                        audit.pooled_survivor_conditional_bounds(**args)
                    continue
                report = audit.pooled_survivor_conditional_bounds(**args)
                self.assertEqual(
                    report["possibly_empty_survivor_arms"],
                    [name for name, i in (("variant", 0), ("comparator", 2))
                     if any(row[i] == 0 for row in legal)],
                )
                possible = {(vs, vl, cs, cl): Fraction(vl, vs) - Fraction(cl, cs)
                            for vs, vl, cs, cl in legal if vs and cs}
                vs_range = report["compatible_variant_survivors"]
                self.assertEqual((vs_range["minimum"], vs_range["maximum"]),
                                 (min(row[0] for row in legal), max(row[0] for row in legal)))
                if not possible:
                    self.assertIsNone(limits(report))
                    self.assertIsNone(report["allocation_witnesses"])
                    self.assertEqual(report["conditional_status"], "undefined_in_all_completions")
                    continue
                expected = min(possible.values()), max(possible.values())
                self.assertEqual(limits(report), expected)
                self.assertEqual(
                    report["conditional_status"],
                    "defined_in_all_completions" if len(legal) == len(possible)
                    else "defined_only_when_both_arms_have_survivors",
                )
                for key, endpoint in zip(("at_lower_bound", "at_upper_bound"), expected):
                    w = report["allocation_witnesses"][key]
                    row = (w["variant_survivors"], w["variant_later_failures"],
                           w["comparator_survivors"], w["comparator_later_failures"])
                    self.assertEqual(possible[row], endpoint)

    def test_exhaustive_input_with_only_pooled_ramp_survival(self):
        self.run_small_roster_oracle(list(reference_arms(2)))

    def test_exhaustive_input_with_optional_per_arm_survival_totals(self):
        self.run_small_roster_oracle(list(reference_arms(2, verified_count=True)))

    def test_shared_survivor_receipt_identifies_direction_for_unequal_rosters(self):
        v, c = arm(5, 4), arm(6, 4)
        call = audit.pooled_survivor_conditional_bounds
        report = call(variant=v, comparator=c, verified_pooled_ramp_survivors=10)
        self.assertEqual(limits(report), (Fraction(1, 12), Fraction(1, 5)))
        self.assertEqual(report["conditional_status"], "defined_in_all_completions")
        reverse = call(variant=c, comparator=v, verified_pooled_ramp_survivors=10)
        self.assertEqual(limits(reverse), (Fraction(-1, 5), Fraction(-1, 12)))

    def test_zero_survival_never_imputed(self):
        call = audit.pooled_survivor_conditional_bounds
        partial = call(variant=arm(2, 2), comparator=arm(2, 2), verified_pooled_ramp_survivors=2)
        self.assertEqual(limits(partial), (Fraction(0), Fraction(0)))
        self.assertEqual(partial["possibly_empty_survivor_arms"], ["variant", "comparator"])
        self.assertEqual(partial["conditional_status"], "defined_only_when_both_arms_have_survivors")
        absent = call(variant=arm(2, 2), comparator=arm(2, 2), verified_pooled_ramp_survivors=1)
        self.assertIsNone(limits(absent))
        self.assertEqual(absent["conditional_status"], "undefined_in_all_completions")

    def test_inconsistent_and_uncertified_denominators_fail(self):
        call = audit.pooled_survivor_conditional_bounds
        for total in (-1, True, 1.0, "2", 11):
            with self.assertRaises(ValueError):
                call(variant=arm(5, 4), comparator=arm(5, 4), verified_pooled_ramp_survivors=total)
        for bad in (arm(5, None), arm(5, True), arm(5, 6), arm(5, 4, typo=1),
                    arm(5, 4, verified_ramp_survivors=0)):
            with self.assertRaisesRegex(ValueError, "variant"):
                call(variant=bad, comparator=arm(5, 4), verified_pooled_ramp_survivors=5)

    def test_cli_publishes_exact_bounds_only_for_feasible_receipts(self):
        command = [sys.executable, str(TOOL), "conditional"]
        for name, n in (("variant", 5), ("comparator", 6)):
            for field, value in (("attempted", n), ("ramp-failures", 0), ("ramp-unknown", n),
                                 ("later-failures", 0), ("later-unknown", 0),
                                 ("verified-final-failures", 4)):
                command.extend([f"--{name}-{field}", str(value)])
        command.append("--verified-pooled-ramp-survivors")
        good = subprocess.run(command + ["10"], check=True, capture_output=True, text=True)
        self.assertEqual(limits(json.loads(good.stdout)), (Fraction(1, 12), Fraction(1, 5)))
        bad = subprocess.run(command + ["12"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, "")
        self.assertIn("conflicts with the two arm rosters", bad.stderr)
