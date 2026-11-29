"""Exact finite-roster restricted failure-time limits, including open sides."""
from fractions import Fraction as F
from itertools import product
import unittest
from groupbench.interval_evaluation import bound_paired_restricted_failure_time as bound


class RestrictedFailureTests(unittest.TestCase):
    def test_bracket_end_imputation_can_reverse_a_nonidentified_ranking(self):
        rows = [('i',0,8,4,6),('j',10,None,10,None)]
        out = bound(rows,expected_roster=[('i','g'),('j','g')],horizon=10)
        self.assertEqual(out['row_weighted']['b_minus_a_bounds'], (-2,3))
        self.assertEqual(out['row_weighted']['b_minus_a_endpoints_attainable'], (False,False))
        tightened = bound([('i',5,8,4,6),rows[1]],expected_roster=[('i','g'),('j','g')],horizon=10)
        self.assertEqual(tightened['row_weighted']['b_minus_a_bounds'], (-2,F(1,2)))

    def test_absent_zero_and_at_horizon_distinct(self):
        row = ('r', None, None, 0, None)
        roster = [('r','g')]
        def out(h):
            return bound([row],expected_roster=roster,horizon=h)['row_weighted']
        self.assertEqual(out(2)['b_minus_a_endpoints_attainable'],(False,True))
        self.assertEqual(out(0)['b_minus_a_endpoints_attainable'],(True,True))
        self.assertEqual(out(0)['b_minus_a_bounds'], (0,0))
        exact = bound([('r',None,0,2,None)],expected_roster=roster,horizon=2)['row_weighted']
        self.assertEqual(exact['b_minus_a_bounds'],(2,2))
        self.assertEqual(exact['b_minus_a_endpoints_attainable'],(True,True))

    def test_unequal_group_weights_and_cartesian_corner_oracle(self):
        windows = ((None,None),(None,0),(None,2),(0,1),(1,2),(2,None))
        rows = [('r',0,1,2,None),('s',None,0,None,0),('t',None,None,0,1)]
        roster = [('r','x'),('s','x'),('t','y')]
        for h, a, b in product(range(3),windows,windows):
            sample = [*rows[:2],('t',*a,*b)]
            result = bound(sample[::-1],expected_roster=roster,horizon=h)
            def closure(last,first):
                # Relax exact boundary to its one-sided limit for extrema.
                return {min(h,t) for t in range(4)
                        if (last is None or t>=last) and (first is None or t<=first)}
            states = [set(y-x for x,y in product(closure(*row[1:3]),closure(*row[3:]))) for row in sample]
            for key, ws in (('row_weighted',(F(1,3),)*3),('equal_group',(F(1,4),F(1,4),F(1,2)))):
                vals = [sum(w*v for w,v in zip(ws,s)) for s in product(*states)]
                self.assertEqual(result[key]['b_minus_a_bounds'],(min(vals),max(vals)))

    def test_invalid_brackets_and_roster(self):
        base = [('r',0,1,None,None)]
        roster = [('r','g')]
        for rows, ids, h in ((base,roster,-1),(base,roster,True),(base,roster+[('s','g')],1),
                             (base*2,roster,1),([('r',1,1,None,None)],roster,1),
                             ([('r',None,-1,None,None)],roster,1)):
            with self.assertRaises(ValueError):
                bound(rows,expected_roster=ids,horizon=h)
