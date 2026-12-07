from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import unittest

from test_fit_iv_portable_hybrid import spec
from test_run_iv_nested_physics_residual import payload, training
from tools.fit_iv_portable_hybrid import fit_hybrid
from tools.iv_portable_hybrid_bundle import bundle_bytes
from tools.iv_process_band_workflow import calibrate, predict_bands, score_frozen_bands
from tools.predict_iv_portable_hybrid import predict_hybrid


@unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
class ProcessBandWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True)
        plan, observations = spec([[[-1, -1]], [[0, 0]], [[1, 1]]])
        fitted, _ = fit_hybrid(cls.native, payload(plan), payload(training(observations)))
        cls.model = fitted
        cls.blob = bundle_bytes(fitted)

    def fixture(self, n):
        plan = {"schema_version": "clotho.iv_group_band_design.v1",
                "model_sha256": sha256(self.blob).hexdigest(), "alpha": "1/10",
                "current_scale_a": 1e-6, "grid": [], "roster": []}
        grid = self.model["backbone"]["grid"]
        for i,k in enumerate(grid):
            plan["grid"].append(dict(branch_id=k["branch"],voltage_v=float(Fraction(k["voltage"])),
                                      modulation=2.0 if i == 4 else 1.0))
        plan["roster"] = [{"device_id": f"d{g}-{j}", "group_id": f"g{g}", "role": "fit"}
                          for g in range(4) for j in range(3)]
        def query(groups, role):
            rows = []
            for group in groups:
                for j, x in enumerate((-1,1)):
                    d = f"{group}.{j}"
                    rows.append(dict(device_id=d,features=[x]))
                    plan["roster"].append(dict(device_id=d,role=role,group_id=group))
            return {"rows":rows}
        calibration = query([f"cal{k:02d}" for k in range(n)],"calibration")
        target = query(["target"],"target")
        base = predict_hybrid(self.native,self.model,calibration)["rows"]
        truth = []
        modulation = {(r["branch_id"],r["voltage_v"]):r["modulation"] for r in plan["grid"]}
        for r in base:
            d,b,v,i = (r[k] for k in ("device_id","branch_id","voltage_v","current_a"))
            group = int(d.split(".")[0][3:])+1
            error = .01*group*modulation[b,v]
            label = 1e-6*math.sinh(math.asinh(i/1e-6)+error)
            truth.append(dict(device_id=d,branch_id=b,voltage_v=v,current_a=label))
        return plan,calibration,truth,target

    def test_calibrate_once_predict_without_calibration_rows(self):
        plan,cal,truth,target = self.fixture(9)
        bp = payload(plan)
        capsule, d = calibrate(self.native,self.blob,bp,payload(cal),payload(truth))
        self.assertEqual(d["complete_groups"],9)
        self.assertEqual(capsule["radius"]["rank"],9)
        self.assertAlmostEqual(capsule["radius"]["radius"],.09)
        b = payload(capsule)
        self.assertNotIn(b'"cal08',b)
        self.assertNotIn(b'"scores"',b)
        del truth,cal
        out = predict_bands(self.native,self.blob,bp,b,payload(target))
        self.assertTrue(all(r["state"]=="FINITE_GROUP_BAND" for r in out["rows"]))
        self.assertTrue(all(r["lower_a"] <= r["current_a"] <= r["upper_a"] for r in out["rows"]))
        self.assertEqual(len(out["rows"]),28)
        self.assertEqual(out["calibration_sha256"],sha256(b).hexdigest())

    def test_unknown_or_too_few_never_become_finite(self):
        for n,unknown,status in [(8,False,"HOLD_INSUFFICIENT_GROUPS"),(9,True,"HOLD_UNKNOWN_RANK")]:
            with self.subTest(n=n,unknown=unknown):
                plan,cal,truth,target = self.fixture(n)
                if unknown:
                    truth[3]["current_a"] = None
                p = payload(plan)
                capsule,_ = calibrate(self.native,self.blob,p,payload(cal),payload(truth))
                self.assertEqual(capsule["radius"]["status"],status)
                out = predict_bands(self.native,self.blob,p,payload(capsule),payload(target))
                self.assertTrue(all(r["state"]==status and r["lower_a"] is None
                                and r["upper_a"] is None for r in out["rows"]))

    def test_plan_and_roles_cannot_change_after_calibration(self):
        p,c,t,q = self.fixture(9)
        bp = payload(p)
        capsule,_ = calibrate(self.native,self.blob,bp,payload(c),payload(t))
        with self.assertRaisesRegex(ValueError,"different frozen"):
            changed = deepcopy(p)
            changed["grid"][0]["modulation"] = 3.0
            predict_bands(self.native,self.blob,payload(changed),payload(capsule),payload(q))
        with self.assertRaisesRegex(ValueError,"frozen design model"):
            predict_bands(self.native,self.blob+b" ",bp,payload(capsule),payload(q))
        with self.assertRaisesRegex(ValueError,"role|enrollment"):
            predict_bands(self.native,self.blob,bp,payload(capsule),payload(c))
        tm = deepcopy(t)
        tm[0]["device_id"] = "target.0"
        with self.assertRaises(ValueError):
            calibrate(self.native,self.blob,bp,payload(c),payload(tm))
        q["rows"][0]["current_a"] = 0.0
        with self.assertRaises(ValueError):
            predict_bands(self.native,self.blob,bp,payload(capsule),payload(q))

    def test_score_uses_only_frozen_bands_and_reports_one_knot_hiding_group_miss(self):
        p,c,t,q = self.fixture(9)
        bp = payload(p)
        capsule,_ = calibrate(self.native,self.blob,bp,payload(c),payload(t))
        out = predict_bands(self.native,self.blob,bp,payload(capsule),payload(q))
        held = [{k: row[k] for k in ("device_id","branch_id","voltage_v","current_a")}
                for row in out["rows"]]
        good = score_frozen_bands(bp,payload(out),payload(held))
        self.assertEqual(good["known_covered_groups"],1)
        held[-1]["current_a"] = 2*out["rows"][-1]["upper_a"]+1.0
        bad = score_frozen_bands(bp,payload(out),payload(held))
        self.assertEqual(bad["known_missed_groups"],1)
        self.assertEqual(bad["knotwise_descriptive"]["covered"],27)
        out["design_sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError, "frozen design"):
            score_frozen_bands(bp,payload(out),payload(held))
