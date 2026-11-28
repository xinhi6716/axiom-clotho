"""Exercise joint paired whole-group coverage against independent exact completions."""
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import unittest

from groupbench.interval_evaluation import (
    bound_paired_interval_coverage,
    bound_paired_whole_group_coverage,
)


class PairedWholeGroupCoverageTests(unittest.TestCase):
    def test_per_row_and_whole_group_contrast_can_reverse(self):
        roster = [(str(i), 'x' if i < 3 else 'y') for i in range(6)]
        a = [1,0,0,1,0,0]
        b = [1,1,1,0,0,0]
        rows = [(str(i),0,0,a[i],a[i],b[i],b[i]) for i in range(6)]
        self.assertEqual(bound_paired_interval_coverage(
            rows, expected_roster=roster)['row_weighted_coverage_b_minus_a_bounds'], (F(-1,6),)*2)
        report = bound_paired_whole_group_coverage(rows, expected_roster=roster)
        self.assertEqual(report['whole_group_coverage_b_minus_a_bounds'], (F(1,2),)*2)
        self.assertEqual(report['by_group']['x']['possible_joint_coverage'], ((False,False),))
        self.assertEqual(report['by_group']['y']['possible_joint_coverage'], ((False,True),))

    def test_identical_intervals_preserve_exact_tie_even_with_unresolved_truth(self):
        rows = [('r',0,3,1,2,1,2),('s',0,3,0,1,0,1)]
        report = bound_paired_whole_group_coverage(rows, expected_roster=[('r','g'),('s','g')])
        self.assertEqual(report['whole_group_coverage_b_minus_a_bounds'],(0,0))
        self.assertEqual(report['by_group']['g']['possible_joint_coverage'], ((False,False),(True,True)))

    def test_finite_exhaustive_half_grid_oracle_for_closed_endpoints(self):
        intervals = tuple(combinations_with_replacement(range(3),2))
        candidates = list(product(intervals,repeat=3))
        fixed = (0,2,0,0,1,2)
        roster = [('r','g'),('s','g')]
        def outcomes(interval, a, b):
            return [(a[0]<=v<=a[1], b[0]<=v<=b[1])
                    for v in (F(i,2) for i in range(2*interval[0],2*interval[1]+1))]
        for t, a, b in candidates:
            wanted = sorted({(all((u[0],v[0])),all((u[1],v[1])))
                             for u,v in product(outcomes(t,a,b),outcomes((0,2),(0,0),(1,2)))})
            got = bound_paired_whole_group_coverage([('s',*fixed),('r',*t,*a,*b)],
                                                   expected_roster=roster)
            self.assertEqual(got['by_group']['g']['possible_joint_coverage'], tuple(wanted))
            values = [bv-av for av,bv in wanted]
            self.assertEqual(got['whole_group_coverage_b_minus_a_bounds'], (min(values),max(values)))

    def test_roster_and_closed_endpoint_validation_no_silent_subsetting(self):
        row=('r',0,1,0,1,0,1)
        roster=[('r','g')]
        for rows, expected in (([row,row],roster),([row],roster+[('s','g')]),([row],roster*2),
                               ([('r',1,0,0,1,0,1)],roster),([('r',None,1,0,1,0,1)],roster)):
            with self.assertRaises(ValueError):
                bound_paired_whole_group_coverage(rows,expected_roster=expected)
