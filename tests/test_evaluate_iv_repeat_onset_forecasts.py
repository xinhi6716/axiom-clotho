from fractions import Fraction
from itertools import combinations, product
import math
import unittest

from tools.evaluate_iv_repeat_onset_forecasts import compare_repeat_onset_forecasts as compare


def obs(d, g, r, truth, ref=(.5,.5), cand=(.75,.25)):
    def pmf(p):
        return None if p is None else list(p)
    return dict(device_id=d,group_id=g,repeat_id=r,possible_bins=truth,
                reference=pmf(ref),candidate=pmf(cand))


class CompareRepeatOnset(unittest.TestCase):
    def test_observation_compatibility_can_hide_entire_rank(self):
        x=compare([obs("d","g","r",[0,1],(1.,0.),(0.,1.))],2)
        self.assertEqual(x["paired_rps_delta_bounds_all_enrolled"],[-1.,1.])
        self.assertEqual(x["unknown_repeats"],1)
        self.assertIsNone(x["paired_nll_delta_informative"])

    def test_loss_bounds_keep_only_common_truth_assignments(self):
        a=obs("d","g","r",[0,2],(.5,.25,.25),(.25,.5,.25))
        x=compare([a],3)
        self.assertAlmostEqual(x["paired_nll_delta_informative"],math.log(.75/.5))
        # Cut 1 has the same cumulative mass in both arms, so only cut 0 changes.
        self.assertEqual(x["paired_rps_delta_bounds_all_enrolled"],[-.09375,.15625])

    def test_hierarchical_mean_respects_each_level(self):
        rows=[obs("a","g","r1",[0]),obs("a","g","r2",[0]),
              obs("b","g","r1",[1]),obs("c","h","r1",[1])]
        x=compare(rows,2)
        want=((math.log(.5/.75)+math.log(.5/.25))/2+math.log(.5/.25))/2
        self.assertAlmostEqual(x["paired_nll_delta_informative"],want)
        self.assertEqual(x["paired_rps_delta_bounds_all_enrolled"],[.1875,.1875])
        self.assertEqual((x["planned_groups"],x["planned_devices"],x["planned_repeats"]),(2,3,4))

    def test_abstentions_and_unknown_do_not_count_as_likelihood_wins(self):
        rows=[obs("a","g","r1",None),obs("b","h","r1",[0],None,None)]
        x=compare(rows,2)
        self.assertEqual(x["issued_groups"],1)
        self.assertEqual(x["informative_issued_repeats"],0)
        self.assertIsNone(x["paired_nll_delta_informative"])
        self.assertIsNone(x["paired_rps_delta_bounds_all_enrolled"])
        self.assertEqual(x["paired_rps_delta_bounds_issued"],[-.1875,.3125])

    def test_invalid_rows_rejected(self):
        key=obs("a","g","r1",[0])
        for rows in ([key,key], [key,dict(key,group_id="h",repeat_id="r2")],
                     [dict(key,possible_bins=[True])], [dict(key,possible_bins=[1,0])],
                     [dict(key,possible_bins=[])], [dict(key,candidate=None)],
                     [dict(key,reference=[.8,.8])], [dict(key,reference=[0,1])],
                     [dict(key,reference=[float("nan"),0])]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                compare(rows,2)

    def test_exact_dyadic_oracle(self):
        pmfs=[tuple(Fraction(a,4) for a in p)
              for p in product(range(5),repeat=3) if sum(p)==4]
        supports=[s for n in range(1,4) for s in combinations(range(3),n)]
        def rps(p,y):
            return sum((sum(p[:k+1])-(y<=k))**2 for k in range(2))/2
        for pa,pb in product(pmfs,repeat=2):
            for s in supports:
                if len(s)<3 and (sum(pa[i] for i in s)==0 or sum(pb[i] for i in s)==0):
                    continue
                x=compare([obs("d","g","r",list(s),list(map(float,pa)),list(map(float,pb)))],3)
                want=[rps(pb,y)-rps(pa,y) for y in s]
                self.assertEqual(x["paired_rps_delta_bounds_all_enrolled"],[min(want),max(want)])
