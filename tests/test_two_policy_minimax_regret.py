import unittest
from fractions import Fraction as F

from groupbench.metrics import summarize_two_policy_minimax_regret


class TwoPolicyMinimaxRegretTest(unittest.TestCase):
    def test_preference_under_ambiguous_sign_and_fixed_premium(self):
        opts = summarize_two_policy_minimax_regret((F(-3, 2), F(1, 2)))
        self.assertEqual(opts["minimax_pure_policies"], ("B",))
        self.assertEqual(opts["minimax_pure_regret"], F(1, 2))
        self.assertEqual(opts["minimax_mixed_b_probability_bounds"], (F(3, 4), F(3, 4)))
        self.assertEqual(opts["minimax_mixed_expected_regret"], F(3, 8))
        premium = summarize_two_policy_minimax_regret((F(-3, 2), F(1, 2)), fixed_b_premium=F(1, 2))
        self.assertEqual(premium["minimax_pure_policies"], ("A", "B"))
        self.assertEqual(premium["minimax_pure_regret"], 1)

    def test_exact_endpoints_and_candidate_breakpoint_oracle(self):
        for lo in range(-7, 7):
            for hi in range(lo, 8):
                result = summarize_two_policy_minimax_regret((lo, hi))
                def loss(p):
                    return max(max(p*d, (p-1)*d) for d in (lo, hi))
                endpoints = [F(0), F(1)]
                if lo < 0 < hi:
                    endpoints.append(-F(lo, hi-lo))
                oracle = min(map(loss, endpoints))
                self.assertEqual(result["minimax_mixed_expected_regret"], oracle)
                for p in result["minimax_mixed_b_probability_bounds"]:
                    self.assertEqual(loss(p), oracle)

    def test_exact_inputs_and_total_indifference(self):
        for v in ((2, 1), (0., 1.), (False, 1), [0, 1], (0,)):
            with self.subTest(v=v), self.assertRaises(ValueError):
                summarize_two_policy_minimax_regret(v)
        with self.assertRaises(ValueError):
            summarize_two_policy_minimax_regret((-2, 1), fixed_b_premium=float("inf"))
        ties = summarize_two_policy_minimax_regret((0, 0))
        self.assertEqual(ties["minimax_mixed_b_probability_bounds"], (0, 1))
        self.assertEqual(ties["minimax_mixed_expected_regret"], 0)
