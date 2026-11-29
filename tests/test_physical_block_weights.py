from decimal import Decimal
from fractions import Fraction
import unittest

from groupbench.elapsed_lag_support import audit_physical_block_weights as audit


class PhysicalBlockWeightTests(unittest.TestCase):
    def test_fixed_group_mass_invariant_to_record_duplication(self):
        roster = [(str(i), name) for i,name in enumerate("abcd")]
        a = audit([("0", 7), ("1", 1), ("2", 1), ("3", 1)],
                  expected_roster=roster, maximum_block_share=Decimal("0.3333"))
        repeated = [(str(i), "a" if i < 7 else "bcd"[i-7]) for i in range(10)]
        b = audit([(i, 1) for i, _ in reversed(repeated)], expected_roster=repeated,
                  maximum_block_share=Decimal("0.3333"))
        self.assertEqual(a["n_rows"], 4)
        self.assertEqual(b["n_rows"], 10)
        for report in (a, b):
            self.assertEqual(report["n_positive_mass_blocks"], 4)
            self.assertEqual(report["maximum_block_share"], Fraction(7,10))
            self.assertEqual(report["sum_squared_block_shares"], Fraction(13,25))
            self.assertEqual(report["minimum_remaining_mass_fraction_after_one_loss"], Fraction(3,10))
            self.assertIs(report["within_declared_share_cap"], False)

    def test_exact_threshold_zero_mass_and_no_implicit_cap(self):
        roster = [("x", "opaque-A"), ("y", "opaque-B")]
        masses = [("x", 2), ("y", 0)]
        got = audit(masses, expected_roster=roster)
        self.assertIsNone(got["within_declared_share_cap"])
        self.assertEqual((got["n_declared_blocks"], got["n_positive_mass_blocks"]), (2, 1))
        self.assertNotIn("opaque", str(got))
        self.assertIs(audit(masses, expected_roster=roster, maximum_block_share=1)
                      ["within_declared_share_cap"], True)
        self.assertIs(audit(masses, expected_roster=roster,
                            maximum_block_share=Decimal("0.99999999999999999999"))
                      ["within_declared_share_cap"], False)

    def test_invalid_or_substituted_roster_rejected(self):
        roster = [("a", "x"), ("b", "y")]
        for rows in [[("a", 0), ("b", 0)], [("a", 1), ("c", 1)],
                     [("a", -1), ("b", 1)], [("a", 1), ("a", 1)],
                     [("a", True), ("b", 1)], [("a", 1)]]:
            with self.assertRaises(ValueError):
                audit(rows, expected_roster=roster)
