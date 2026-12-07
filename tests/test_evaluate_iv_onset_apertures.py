from fractions import Fraction
from itertools import combinations, product
from unittest import TestCase

from tools.evaluate_iv_onset_apertures import score_onset_apertures
from tools.evaluate_iv_onset_distributions import score_onset_distributions


def row(d, g, support, p, pred):
    return dict(device_id=d, group_id=g, observed_bins=support, probabilities=p, predicted_bin=pred)


def independent(p, y):
    n = len(p)
    q = [Fraction(x) for x in p]
    rps = sum((sum(q[:k+1]) - (y <= k))**2 for k in range(n-1))/(n-1)
    state = 0 if y == 0 else 2 if y == n-1 else 1
    pp = q[0], sum(q[1:-1]), q[-1]
    brier = sum((mass - (s == state))**2 for s, mass in enumerate(pp))
    return rps, brier


class OnsetApertures(TestCase):
    def test_noncontiguous_support_never_fills_holes(self):
        out = score_onset_apertures([row("d0", "g0", [0, 4], [0.,0.,1.,0.,0.], 2)], 5)
        self.assertEqual(out["macro_rps_bounds_all_enrolled"], [.5,.5])
        self.assertEqual(out["macro_state_brier_bounds_all_enrolled"], [2.,2.])
        self.assertEqual(out["macro_exact_bin_accuracy_bounds_all_enrolled"], [0.,0.])
        self.assertEqual(out["macro_state_accuracy_bounds_all_enrolled"], [0.,0.])

    def test_partial_interior_truth_identifies_state_but_not_exact_hit(self):
        result = score_onset_apertures([row("d0","g0",[1,2],[0.,1.,0.,0.],1)], 4)
        self.assertEqual(result["macro_state_accuracy_bounds_all_enrolled"], [1.,1.])
        self.assertEqual(result["macro_exact_bin_accuracy_bounds_all_enrolled"], [0.,1.])
        self.assertEqual(result["macro_rps_bounds_all_enrolled"], [0.,1/3])

    def test_group_macro_and_entire_absence_retained(self):
        p = [0.,1.,0.]
        out = score_onset_apertures([row("d1","g1",[1],p,1),
                                      row("d2","g1",[1],p,1),
                                      row("d3","g2",None,p,1),
                                      row("d4","g3",None,None,None)],3)
        self.assertEqual([out[k] for k in ("planned","issued","singleton_observed",
                                           "partially_observed","unknown_observed",
                                           "planned_groups","issued_groups")], [4,3,2,0,2,3,2])
        self.assertIsNone(out["macro_rps_bounds_all_enrolled"])
        self.assertIsNone(out["macro_state_brier_bounds_all_enrolled"])
        self.assertEqual(out["macro_rps_bounds_issued_only"], [0.,.25])
        self.assertEqual(out["macro_state_brier_bounds_issued_only"], [0.,1.])
        self.assertEqual(out["macro_state_accuracy_bounds_all_enrolled"], [1/3,2/3])
        empty = score_onset_apertures([row("d0","g0",None,None,None)],3)
        self.assertIsNone(empty["macro_rps_bounds_issued_only"])
        self.assertIsNone(empty["macro_state_brier_bounds_issued_only"])
        self.assertEqual(empty["macro_exact_bin_accuracy_bounds_all_enrolled"], [0.,0.])

    def test_dyadic_fraction_oracle_and_singleton_legacy_parity(self):
        n = 5
        for counts in product(range(5),repeat=n):
            if sum(counts) != 4:
                continue
            p = [x/4 for x in counts]
            for length in range(1, n+1):
                for bins in combinations(range(n), length):
                    got = score_onset_apertures([row("d0","g0",list(bins),p,2)],n)
                    oracle = [independent(p,y) for y in bins]
                    for i,key in enumerate(("macro_rps_bounds_all_enrolled",
                                             "macro_state_brier_bounds_all_enrolled")):
                        self.assertAlmostEqual(got[key][0], min(x[i] for x in oracle))
                        self.assertAlmostEqual(got[key][1], max(x[i] for x in oracle))
                    if length == 1:
                        base = dict(device_id="d0",group_id="g0",observed_bin=bins[0],
                                    probabilities=p,predicted_bin=2)
                        singleton = score_onset_distributions([base],n)
                        self.assertAlmostEqual(got["macro_rps_bounds_all_enrolled"][0],singleton["macro_rps"])
                        self.assertAlmostEqual(got["macro_state_brier_bounds_all_enrolled"][1],singleton["macro_state_brier"])

    def test_reject_invalid_structure_even_on_abstention(self):
        for y in ([], [1,0], [0,0], [True], [3], [-1], [1.0], [None], (0,1)):
            with self.subTest(y=y), self.assertRaises(ValueError):
                score_onset_apertures([row("d0","g0",y,None,None)],3)
        for p, b in (([0,1,0],None),(None,0),([0,2,0],1),
                     ([0,0.5,0],1),([0,True,0],1),([0,1,0],False)):
            with self.subTest(p=p,b=b), self.assertRaises(ValueError):
                score_onset_apertures([row("d0","g0",None,p,b)],3)
        with self.assertRaises(ValueError):
            score_onset_apertures([row("d0","g0",None,None,None),
                                   row("d0","g1",[0],None,None)],3)
