from fractions import Fraction
from itertools import product
from math import nextafter
from random import Random
import unittest

from groupbench.metrics import paired_fixed_lower_cutoff_tie_audit


class FixedCutoffTieAuditTests(unittest.TestCase):
    def test_exact_boundary_and_equal_aggregate_hide_per_group_switches(self):
        a_cut = 1
        b_cut = 0
        rows = [("x", 1, nextafter(0, 1)), ("y", nextafter(1, 2), -0.0),
                ("z", nextafter(1, 0), nextafter(0, -1))]
        roster = [("x", "A"), ("y", "B"), ("z", "B")]
        out = paired_fixed_lower_cutoff_tie_audit(rows, expected_roster=roster,
                                                  cutoff_a=a_cut, cutoff_b=b_cut)
        pooled = out["pooled"]
        self.assertEqual(pooled["below_equal_above_table"], ((1, 0, 0), (0, 0, 1), (0, 1, 0)))
        self.assertEqual(pooled["strict"]["alert_rate_b_minus_a"], 0)
        self.assertEqual(pooled["inclusive"]["alert_rate_b_minus_a"], 0)
        self.assertEqual(pooled["separate_tie_policy_alert_rate_b_minus_a_bounds"],
                         (Fraction(-1, 3), Fraction(1, 3)))
        self.assertEqual(out["per_group"]["A"]["inclusive"]["alert_rate_b_minus_a"], -1)
        self.assertEqual(out["per_group"]["B"]["inclusive"]["alert_rate_b_minus_a"], Fraction(1, 2))

    def test_all_joint_cells_match_direct_comparisons(self):
        rows = [(str(i), a, b) for i, (a, b) in enumerate(product((-1, 0, 1), repeat=2))]
        roster = [(key, "held") for key, *_ in rows]
        audit = paired_fixed_lower_cutoff_tie_audit(rows, expected_roster=roster, cutoff_a=0, cutoff_b=0)
        self.assertEqual(audit["pooled"]["below_equal_above_table"], ((1, 1, 1),) * 3)
        for name, fn in (("strict", lambda x: x < 0), ("inclusive", lambda x: x <= 0)):
            for i, j in product((0, 1), repeat=2):
                self.assertEqual(audit["pooled"][name]["cells"][f"{i}{j}"],
                                 sum((fn(a), fn(b)) == (i, j) for _, a, b in rows))
        self.assertEqual(audit, paired_fixed_lower_cutoff_tie_audit(
            rows[::-1], expected_roster=roster[::-1], cutoff_a=0, cutoff_b=0))

    def test_disagreement_not_net_rate_and_global_bounds_not_groupwise_bounds(self):
        rows = [("a", 0, 1), ("b", 0, -1), ("c", -1, -1), ("d", -1, -1)]
        roster = [("a", "small"), ("b", "large"), ("c", "large"), ("d", "large")]
        base = paired_fixed_lower_cutoff_tie_audit(rows, expected_roster=roster,
                                                 cutoff_a=0, cutoff_b=0)
        out = paired_fixed_lower_cutoff_tie_audit(rows, expected_roster=roster,
                                                cutoff_a=0, cutoff_b=0,
                                                report_disagreement=True)
        macro = out.pop("equal_group_disagreement")
        self.assertEqual(macro["sharp_rate_bounds"], (Fraction(1, 6), Fraction(1, 2)))
        pooled = out["pooled"].pop("disagreement")
        self.assertEqual(out["pooled"]["inclusive"]["alert_rate_b_minus_a"], -Fraction(1, 4))
        self.assertEqual(pooled["sharp_rate_bounds"], (Fraction(1, 4), Fraction(1, 4)))
        self.assertEqual(macro["rates_by_global_policy"]["a_strict_b_strict"], Fraction(1, 6))
        self.assertEqual(macro["rates_by_global_policy"]["a_inclusive_b_inclusive"], Fraction(1, 2))
        for group in out["per_group"].values():
            self.assertEqual(group.pop("disagreement")["sharp_rate_bounds"][0], 0)
        self.assertEqual(out, base)

        flipped = paired_fixed_lower_cutoff_tie_audit(
            [("x", -1, 1), ("y", 1, -1)], expected_roster=[("x", "g"), ("y", "g")],
            cutoff_a=0, cutoff_b=0, report_disagreement=True)["pooled"]
        self.assertEqual(flipped["strict"]["alert_rate_b_minus_a"], 0)
        self.assertEqual(flipped["disagreement"]["sharp_rate_bounds"], (1, 1))

    def test_exact_global_disagreement_against_direct_decisions(self):
        rng = Random(1600)
        policies = {"strict": lambda x, c: x < c, "inclusive": lambda x, c: x <= c}
        for _ in range(1200):
            a_cut, b_cut = (rng.choice((-1, 0, 1)) for _ in range(2))
            rows = [(str(k), *(rng.choice((-1, 0, 1)) for _ in range(2)))
                    for k in range(rng.randrange(1, 35))]
            roster = [(key, rng.choice(("x", "y", "z", "w"))) for key, *_ in rows]
            grouped = {}
            for (_, a, b), (_, g) in zip(rows, roster):
                grouped.setdefault(g, []).append((a, b))
            got = paired_fixed_lower_cutoff_tie_audit(
                rows, expected_roster=roster, cutoff_a=a_cut, cutoff_b=b_cut,
                report_disagreement=True)

            def direct_pairs(pairs):
                return {f"a_{ka}_b_{kb}": Fraction(
                    sum(a(x, a_cut) != b(y, b_cut) for x, y in pairs), len(pairs))
                    for (ka, a), (kb, b) in product(policies.items(), repeat=2)}

            expected = {g: direct_pairs(pairs) for g, pairs in grouped.items()}
            pooled = direct_pairs([(a, b) for _, a, b in rows])
            macro = {p: sum(stats[p] for stats in expected.values()) / len(expected) for p in pooled}
            checks = [(got["pooled"]["disagreement"], pooled),
                      (got["equal_group_disagreement"], macro)]
            checks += [(got["per_group"][g]["disagreement"], scenarios)
                       for g, scenarios in expected.items()]
            for actual, scenarios in checks:
                self.assertEqual(actual["rates_by_global_policy"], scenarios)
                self.assertEqual(actual["sharp_rate_bounds"],
                                 (min(scenarios.values()), max(scenarios.values())))

    def test_disagreement_flag_rejects_nonboolean(self):
        with self.assertRaisesRegex(ValueError, "report_disagreement"):
            paired_fixed_lower_cutoff_tie_audit(
                [("row", 0, 0)], expected_roster=[("row", "g")],
                cutoff_a=0, cutoff_b=0, report_disagreement=1)

    def test_invalid_roster_and_cutoffs_fail(self):
        row = ("x", 0, 0)
        roster = [("x", "g")]
        for records, expected, cutoff in (
            ([row], roster + [("missing", "g")], 0), ([row, row], roster, 0),
            ([row], roster, True), ([row], roster, float("inf")),
            ([("x", 0, None)], roster, 0),
        ):
            with self.subTest(records=records, expected=expected, cutoff=cutoff), self.assertRaises(ValueError):
                paired_fixed_lower_cutoff_tie_audit(records, expected_roster=expected,
                                                    cutoff_a=cutoff, cutoff_b=0)
