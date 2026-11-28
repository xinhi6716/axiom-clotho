"""Exact, coupled loss-normalization scenario comparisons."""
from fractions import Fraction as F
from itertools import product
import unittest
from groupbench.metrics import paired_group_reference_scaled_mae as score


class PairedGroupReferenceTests(unittest.TestCase):
    def test_fixed_truth_common_error_does_not_make_group_denominators_cancel(self):
        roster = [('r1', 'first'), ('r2', 'second')]
        rows = [('r1', 0, 0, 2), ('r2', 0, 1, 0)]
        scenarios = {'d0': {'first': 3, 'second': 1}, 'd1': {'first': 4, 'second': 2},
                     'd2': {'first': 5, 'second': 3}}
        report = score(rows, expected_roster=roster, reference_scenarios=scenarios)
        self.assertEqual(report['equal_group']['raw_b_minus_a_mae'], F(1,2))
        self.assertEqual(report['equal_group']['scaled_b_minus_a_scenario_bounds'], (F(-1,6), F(1,30)))
        self.assertEqual(report['equal_group']['attaining_scenarios'], ('d0','d2'))
        self.assertEqual(report['row_weighted'], report['equal_group'])
        self.assertEqual(report['equal_group']['b_minus_a_by_scenario']['d1'], 0)

    def test_common_positive_scale_preserves_sign_with_unequal_groups(self):
        roster = [('r1','g1'),('r2','g1'),('r3','g2')]
        rows = [('r1', 4, 0, 3), ('r2', 2, 4, 0), ('r3', 1, 1, 2)]
        report = score(rows[::-1], expected_roster=roster, reference_scenarios={
            'half': {'g1': .5, 'g2': .5}, 'two': {'g1': 2, 'g2': 2}})
        self.assertEqual(report['row_weighted']['raw_b_minus_a_mae'], F(-2,3))
        self.assertEqual(report['equal_group']['raw_b_minus_a_mae'], F(-1,4))
        for block in (report['row_weighted'], report['equal_group']):
            for key, ref in (('half',F(1,2)),('two',2)):
                self.assertEqual(block['b_minus_a_by_scenario'][key],block['raw_b_minus_a_mae']/ref)

    def test_exact_direct_oracle_and_deterministic_ties(self):
        roster = [('a','g'),('b','g'),('c','h')]
        scenarios = {'z': {'g': 2, 'h': 4}, 'a': {'g': .5, 'h': 2},
                     'b': {'g': .5, 'h': 2}}
        y, a = (0,-1,2), (1,2,3)
        for predicted in product((-1,0,1),repeat=3):
            rows = [(key, yi, ai, bi) for (key,_), yi,ai,bi in zip(roster,y,a,predicted)]
            result = score(rows, expected_roster=roster[::-1], reference_scenarios=scenarios)
            for weights, item in (('row_weighted', (F(1,3),)*3),
                                  ('equal_group',(F(1,4),F(1,4),F(1,2)))):
                checks = {}
                for name, reference in scenarios.items():
                    am = sum(w*abs(yi-ai)/F(reference[g]) for (_,g),yi,ai,w in zip(roster,y,a,item))
                    bm = sum(w*abs(yi-bi)/F(reference[g]) for (_,g),yi,bi,w in zip(roster,y,predicted,item))
                    checks[name] = bm-am
                self.assertEqual(result[weights]['b_minus_a_by_scenario'],checks)
                values = tuple(checks.values())
                self.assertEqual(result[weights]['scaled_b_minus_a_scenario_bounds'],(min(values),max(values)))
                result_ids = tuple(min(key for key,val in checks.items() if val == extremum)
                                   for extremum in (min(values),max(values)))
                self.assertEqual(result[weights]['attaining_scenarios'],result_ids)

    def test_no_missing_groups_rows_or_invalid_scales(self):
        roster, rows = [('r','g')], [('r',1,1,1)]
        for declared in ({}, {'bad': {}}, {'bad': {'extra':1}}, {'bad': {'g':1, 'extra':1}},
                         {'bad': {'g':False}}, {'bad': {'g':0}}, {'bad': {'g':-1}},
                         {'bad': {'g':float('inf')}}, {'\ud800':{'g':1}}, {'bad':{'g': None}}):
            with self.assertRaises(ValueError):
                score(rows, expected_roster=roster, reference_scenarios=declared)
        with self.assertRaises(ValueError):
            score(rows, expected_roster=roster+[('missing','g')], reference_scenarios={'ok':{'g':1}})
