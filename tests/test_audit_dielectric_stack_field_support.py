import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_dielectric_stack_field_support import audit


def layer(k, d, e, basis="DIRECT_MEASUREMENT_BOX"):
    return {"id":k,"thickness_nm":d,"permittivity_r":e,"thickness_basis":basis}


def plan(v, *layers):
    return {"model":"IDEAL_LINEAR_PLANAR_SERIES_NO_FREE_INTERFACE_CHARGE", "terminal_v":v,
            "layers":list(layers)}


class FieldTest(unittest.TestCase):
    def test_interface_field_not_nominal_total_average(self):
        p=plan([1,1],layer("a",[2,2],[4,4]),layer("b",[6,6],[12,12]))
        r=audit(p)
        self.assertEqual(r["fields"]["a"]["field_support"],["1/4","1/4"])
        self.assertEqual(r["fields"]["b"]["field_support"],["1/12","1/12"])

    def test_unknown_or_incidental_zero_never_divide(self):
        for x in (layer("a",None,[2,4],"UNKNOWN"), layer("a",[0,1],[2,3]),
                  layer("a",[1,2],[0,2]),layer("a",[1,2],None)):
            self.assertIsNone(audit(plan([1,3],x))["fields"])
        self.assertIsNone(audit(plan(None,layer("a",[1,2],[2,3])))["fields"])
        with self.assertRaises(ValueError):
            audit(plan([1,3],layer("a",[1,2],[2,3],"RECIPE_TIME")))

    def test_signed_interval_exact_world_corners(self):
        boxes=([1,1],[1,2],[2,4])
        for states in itertools.product(boxes,repeat=4):
            d_a,e_a,d_b,e_b=states
            for v in ([-2,-1],[-1,2],[0,3]):
                p=plan(v,layer("a",d_a,e_a),layer("b",d_b,e_b))
                result=audit(p)
                pairs=[(F(V,Ea)/ (F(Da,Ea)+F(Db,Eb)),F(V,Eb)/(F(Da,Ea)+F(Db,Eb)))
                       for V,Da,Ea,Db,Eb in itertools.product(v,d_a,e_a,d_b,e_b)]
                for i,k in enumerate("ab"):
                    vals=[q[i] for q in pairs]
                    self.assertEqual(result["fields"][k]["field_support"],list(map(str,(min(vals),max(vals)))))

    def test_pinned_cli_calibration_label(self):
        p=plan([1,2],layer("a",[2,4],[5,9],"CALIBRATION_DERIVED_BOX"))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"plan.json"
            raw=json.dumps(p).encode()
            path.write_bytes(raw)
            cmd=[sys.executable,"-m","tools.audit_dielectric_stack_field_support",str(path),
                 "--expected-plan-sha256",hashlib.sha256(raw).hexdigest()]
            x=json.loads(subprocess.run(cmd,capture_output=True,check=True).stdout)["fields"]["a"]
            self.assertEqual(x["thickness_basis"],"CALIBRATION_DERIVED_BOX")
            self.assertEqual(x["field_support"],["1/4","1"])
            path.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
