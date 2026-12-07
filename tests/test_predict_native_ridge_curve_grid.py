from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.predict_native_ridge_curve_grid import assemble,compile_plan,pinned,predict


PLAN={"schema_version":"clotho.ridge-current-grid.v1",
      "devices":[{"device_id":"D1","pre_read_features":{"thickness_nm":"2"}},
                 {"device_id":"D2","pre_read_features":{"thickness_nm":"4"}}],
      "branches":[{"branch":"positive","direction":"UP","branch_code":"1","voltage_v":["0","1"]},
                  {"branch":"return","direction":"DOWN","branch_code":"-1","voltage_v":["1","0"]}]}
ART={"schema_version":"clotho.ridge_inference.v1","features":["branch_code","thickness_nm","voltage_v"],"target":"current_a"}
ANSWER=b"row_index,prediction\n0,0\n1,2\n2,3\n3,0\n4,0\n5,4\n6,6\n7,0\n"


class NativeGridTest(unittest.TestCase):
    def test_preserves_branch_sign_device_scan_and_native_ordinal(self):
        csv,layout=compile_plan(PLAN,ART)
        self.assertEqual(csv,b"branch_code,thickness_nm,voltage_v\n1,2,0\n1,2,1\n-1,2,1\n-1,2,0\n1,4,0\n1,4,1\n-1,4,1\n-1,4,0\n")
        self.assertEqual([d["device_id"] for d in assemble(layout,ANSWER)],["D1","D2"])
        self.assertEqual(assemble(layout,ANSWER)[1]["branches"][1]["predicted_current_a"],["6","0"])

    def test_rejects_future_features_aliases_and_bad_scan(self):
        plan=deepcopy(PLAN)
        plan["devices"][0]["pre_read_features"]["current_a"]="2"
        with self.assertRaises(ValueError):
            compile_plan(plan,ART)
        with self.assertRaises(ValueError):
            compile_plan(PLAN,{**ART,"training_x":[]})
        with self.assertRaises(ValueError):
            compile_plan(PLAN,{**ART,"target":"log_current"})
        for field,value in (("branch_code","1.0"),("voltage_v",["0","1"]),("branch","positive")):
            plan=deepcopy(PLAN)
            plan["branches"][1][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                compile_plan(plan,ART)

    def test_missing_reordered_or_nonfinite_rows_fail(self):
        _,layout=compile_plan(PLAN,ART)
        for answer in (ANSWER.replace(b"3,0",b"2,0"),ANSWER.replace(b"1,2",b"1,inf"),
                       ANSWER[:25],ANSWER+b"8,0\n"):
            with self.assertRaises(ValueError):
                assemble(layout,answer)

    def test_private_native_query_and_output_pins(self):
        p,a=(json.dumps(x).encode() for x in (PLAN,ART))
        def native(argv,**kwargs):
            query=Path(argv[argv.index("--csv")+1])
            model=Path(argv[argv.index("--artifact")+1])
            res=Path(argv[argv.index("--out")+1])
            self.assertEqual(model.read_bytes(),a)
            self.assertNotIn(b"current_a",query.read_bytes())
            self.assertNotIn(b"device_id",query.read_bytes())
            self.assertEqual(argv[1:4],["predict","--ridge-inference","true"])
            res.write_bytes(ANSWER)
            return type("Run",(),{"returncode":0})()
        with patch("tools.predict_native_ridge_curve_grid.subprocess.run",side_effect=native):
            out=predict(Path("clotho"),p,a)
        self.assertEqual(out["plan_sha256"],sha256(p).hexdigest())
        self.assertEqual(out["model_sha256"],sha256(a).hexdigest())
        self.assertEqual(out["support"],"PREDICTION_GRID_ONLY_NOT_OBSERVED")
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"plan.json"
            f.write_bytes(p)
            self.assertEqual(pinned(f,sha256(p).hexdigest()),p)
            with self.assertRaises(ValueError):
                pinned(f,"0"*64)
