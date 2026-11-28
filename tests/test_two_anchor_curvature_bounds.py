"""Sharp two-anchor sensitivity under a separately supplied curvature bound."""
from decimal import Decimal as D
from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.interval_evaluation import bound_log_lifetime_from_two_anchors as bounds


class TwoAnchorCurvatureTests(unittest.TestCase):
    def test_two_accelerated_anchors_do_not_identify_operating_lifetime(self):
        anchors = ((0,0,0),(1,1,1))
        outer = bounds(anchors, target_x=2, curvature_bound=1)
        self.assertEqual(outer['linear_log_lifetime_bounds'], (2,2))
        self.assertEqual(outer['log_lifetime_bounds'], (1,3))
        self.assertEqual(outer['curvature_margin'], 1)
        self.assertEqual(outer['region'], 'extrapolation')
        middle = bounds(anchors, target_x=.5, curvature_bound=1)
        self.assertEqual(middle['curvature_margin'], F(1,8))
        self.assertEqual(middle['log_lifetime_bounds'], (F(3,8),F(5,8)))
        self.assertEqual(middle['region'], 'interpolation')
        self.assertEqual(bounds(anchors, target_x=1, curvature_bound=1)['region'], 'anchor')

    def test_direct_quadratic_extrema_for_both_anchor_orders(self):
        anchors = ((-1,-1,2),(2,0,4))
        for target in (-3,-1,0,1,2,3,4):
            y_lo = bounds(anchors, target_x=target, curvature_bound=3)
            y_hi = bounds(anchors[::-1], target_x=target, curvature_bound=3)
            self.assertEqual(y_lo,y_hi)
            weights = (1-F(target+1,3),F(target+1,3))
            y = [w0*weights[0] + w1*weights[1] + F(c,2)*(target+1)*(target-2)
                 for w0,w1,c in product((-1,2),(0,4),(-3,3))]
            self.assertEqual(y_lo['log_lifetime_bounds'], (min(y),max(y)))

    def test_known_anchor_left_endpoint_and_exact_declared_decimal(self):
        anchors = ((D('0.1'),-2,-1),(D('0.3'),0,1))
        self.assertEqual(bounds(anchors, target_x=D('.1'), curvature_bound=99)['log_lifetime_bounds'], (-2,-1))
        self.assertEqual(bounds(anchors, target_x=D('.2'), curvature_bound=2)['log_lifetime_bounds'],
                         (F(-101,100),F(1,100)))

    def test_invalid_curvature_and_metadata_fail_closed(self):
        anchors = ((0,0,0),(1,1,1))
        for c in (-1, None, True, float('inf')):
            with self.assertRaises(ValueError):
                bounds(anchors, target_x=2, curvature_bound=c)
        for a in ((), ((0,0,0),), ((0,0,0),(0,1,1)), ((0,1,0),(1,0,1)),
                  ((0,0,0),(1,0,1),(2,0,1)), ((0,0,0),(None,1,1))):
            with self.assertRaises(ValueError):
                bounds(a, target_x=2, curvature_bound=1)
