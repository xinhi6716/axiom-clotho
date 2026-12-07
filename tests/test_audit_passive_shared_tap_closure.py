from copy import deepcopy
from fractions import Fraction
from itertools import combinations_with_replacement,product
import unittest

from tools.audit_passive_shared_tap_closure import audit


def receipt(cal,volts,currents=(1,-2)):
    scope=dict(path_id="path-a",fixture_epoch_id="epoch-a",force_sense_map_id="sense-a")
    return dict(scope,calibration=dict(scope,calibration_id="ref-a",
                         passive_linear_same_path=True,independent_of_held_points=True,
                         resistance_ohm=list(cal)),
                held_points=[dict(scope,held_point_id=f"held-{i}",held_out=True,
                                  current_a=c,tap_drop_v=list(v))
                             for i,(c,v) in enumerate(zip(currents,volts))])


class SharedTapClosure(unittest.TestCase):
    def test_each_point_passes_but_same_resistance_is_impossible(self):
        out=audit(receipt([1,5],[[1,2],[-10,-8]]))
        self.assertTrue(out["separately_compatible"])
        self.assertEqual(out["status"],"NO_COMMON_CALIBRATED_RESISTANCE")
        self.assertIsNone(out["shared_resistance_ohm"])
        self.assertEqual(out["extremal_constraint_witnesses"],{
            "lower":{"kind":"HELD_POINT","id":"held-1","resistance_ohm":"4"},
            "upper":{"kind":"HELD_POINT","id":"held-0","resistance_ohm":"2"}})

    def test_closed_shared_point_is_compatible_not_validation(self):
        out=audit(receipt([1,3],[[1,2],[-10,-4]]))
        self.assertEqual(out["status"],"COMPATIBLE_NOT_VALIDATED")
        self.assertEqual(out["shared_resistance_ohm"],["2","2"])

    def test_literal_rational_corner_and_midpoint_oracle(self):
        intervals=list(combinations_with_replacement(range(-2,3),2))
        for cal,v0,v1,currents in product([(0,1),(1,2)],intervals,intervals,[(1,2),(2,-1),(-1,-2)]):
            out=audit(receipt(cal,(v0,v1),currents))
            # Endpoints all sit on a half-unit lattice. For any nonempty
            # closed intersection the nearest lattice point is itself feasible.
            physical=[Fraction(j,2) for j in range(0,5)
                      if cal[0]<=Fraction(j,2)<=cal[1] and
                      all(lo<=c*Fraction(j,2)<=hi for c,(lo,hi) in zip(currents,(v0,v1)))]
            expected=[str(f(physical)) for f in (min,max)] if physical else None
            self.assertEqual(out["shared_resistance_ohm"],expected)

    def test_scope_and_independence_fail_closed(self):
        valid=receipt([1,3],[[1,2],[-10,-4]])
        for name,value in (("path_id","other"),("fixture_epoch_id","other"),
                           ("force_sense_map_id","other"),("held_out",False),
                           ("current_a",0),("current_a",1.1),("tap_drop_v",[2,1]),
                           ("held_point_id","held-0")):
            doc=deepcopy(valid)
            doc["held_points"][1][name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):
                audit(doc)
        doc=deepcopy(valid)
        doc["calibration"]["independent_of_held_points"]=False
        with self.assertRaises(ValueError):
            audit(doc)
