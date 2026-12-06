from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_passive_epoch_design import audit


def row(name,s,i,q,group=None):
    return {"id":name,"capture_group":group or name,"s":s,"i":i,"q":q}


def plan(q=-1):
    return {"fit_passive":[row("a",0,1,1),row("b",1,1,1),row("c",0,-1,1)],
            "held_passive":[row("h",-1,2,q)], "target":row("t",-1,2,q)}


class DesignTest(unittest.TestCase):
    def test_same_vs_cross_perfect_design(self):
        p = plan()
        blocked = audit(p)
        self.assertEqual(blocked["fit_rank"],2)
        self.assertEqual(blocked["hold_reasons"],["TARGET_NOT_ESTIMABLE_FROM_PASSIVE_FIT"])
        p["fit_passive"][-1] = row("c",0,1,-1)
        self.assertEqual(audit(p)["fit_rank"],3)
        self.assertEqual(audit(p)["status"],"DESIGN_READY")

    def test_rank_two_can_estimate_a_fixed_in_plane_target(self):
        out=audit(plan(1))
        self.assertEqual((out["fit_rank"],out["target_estimable"],out["status"]),(2,True,"DESIGN_READY"))

    def test_estimability_is_not_a_matched_independent_hold(self):
        p=plan(1)
        p["held_passive"]=[row("h",-1,-2,1),row("h2",-1,2,1,"b")]
        r=audit(p)
        self.assertTrue(r["target_estimable"])
        self.assertEqual(r["reused_capture_groups"],["b"])
        self.assertEqual(r["matched_holdout_ids"],[])
        self.assertEqual(r["hold_reasons"],["CAPTURE_GROUP_REUSED_ACROSS_ROLES",
                                            "NO_INDEPENDENT_TARGET_MATCHED_PASSIVE_HOLDOUT"])
        p["held_passive"]=[row("h",-1,"2.0",1)]
        self.assertEqual(audit(p)["matched_holdout_ids"],["h"])

    def test_even_at_zero_current_declared_state_must_match(self):
        p=plan(1)
        p["target"]=row("t",1,0,-1)
        p["held_passive"]=[row("h",1,0,1)]
        r=audit(p)
        self.assertTrue(r["target_estimable"])
        self.assertEqual(r["status"],"HOLD")

    def test_exact_arithmetic_and_row_order(self):
        p=plan()
        p["fit_passive"]=[row("a","1/7", "2/11",-1),row("b",1,0,1),row("c",0,1,1)]
        self.assertEqual(audit(p)["fit_rank"],3)
        p["fit_passive"].reverse()
        out=audit(p)
        self.assertEqual((out["status"],out["fit_rank"]),("DESIGN_READY",3))

    def test_rank_full_but_signed_error_amplification_holds(self):
        p=plan()
        p["fit_passive"][-1]=row("c",0,1,-1)
        certificate={"max_target_error_v":"2/5","weights":[
            {"fit_id":"a","weight":1,"max_abs_error_v":"1/10"},
            {"fit_id":"b","weight":-1,"max_abs_error_v":"1/10"},
            {"fit_id":"c","weight":2,"max_abs_error_v":"1/10"}]}
        p["reconstruction"]=certificate
        o=audit(p)
        self.assertEqual((o["status"],o["fit_rank"]),("DESIGN_READY",3))
        self.assertEqual(o["reconstruction"]["worst_case_target_error_v"],"2/5")
        certificate["max_target_error_v"]="399/1000"
        o=audit(p)
        self.assertEqual(o["hold_reasons"],["FROZEN_WEIGHT_ERROR_EXCEEDS_TARGET_LIMIT"])
        self.assertTrue(o["target_estimable"])
        certificate["weights"][1]["weight"]=1
        o=audit(p)
        self.assertEqual(o["hold_reasons"],["FROZEN_WEIGHTS_DO_NOT_RECONSTRUCT_TARGET"])
        self.assertIsNone(o["reconstruction"]["worst_case_target_error_v"])

    def test_witness_cannot_borrow_held_row_or_cancel_a_hard_error(self):
        p=plan(1)
        good={"fit_id":"a","weight":2,"max_abs_error_v":0}
        for weights in ([{**good,"fit_id":"h"}], [good, good],
                        [{**good,"max_abs_error_v":-1}], [{**good,"weight":True}]):
            with self.subTest(weights=weights),self.assertRaises(ValueError):
                audit({**p,"reconstruction":{"weights":weights,"max_target_error_v":0}})
        p["target"]=row("t",0,0,1)
        p["held_passive"]=[row("h",0,0,1)]
        o=audit({**p,"reconstruction":{"weights":[],"max_target_error_v":0}})
        self.assertEqual(o["status"],"DESIGN_READY")
        self.assertEqual(o["reconstruction"]["worst_case_target_error_v"],"0")

    def test_declared_common_error_cancels_only_for_matching_loadings(self):
        p=plan()
        p["fit_passive"][-1]=row("c",0,1,-1)
        p["target"]=row("t",1,0,-1)
        p["held_passive"]=[row("h",1,0,-1)]
        weights=[{"fit_id":"a","weight":-1,"max_abs_error_v":"1/16"},
                 {"fit_id":"b","weight":1,"max_abs_error_v":"1/16"}]
        term={"term_id":"zero","radius_v":"1/2","loadings":[
            {"fit_id":"a","factor":1},{"fit_id":"b","factor":1}]}
        p["reconstruction"]={"max_target_error_v":"1/8","weights":weights,
                             "shared_error_terms":[term]}
        o=audit(p)
        self.assertEqual(o["status"],"DESIGN_READY")
        self.assertEqual(o["reconstruction"]["row_residual_error_v"],"1/8")
        self.assertEqual(o["reconstruction"]["shared_terms"]["zero"]["signed_target_loading"],"0")
        term["loadings"][1]["factor"]="1/2"
        o=audit(p)
        self.assertEqual(o["hold_reasons"],["FROZEN_WEIGHT_ERROR_EXCEEDS_TARGET_LIMIT"])
        self.assertEqual(o["reconstruction"]["shared_terms"]["zero"]["signed_target_loading"],"-1/2")
        self.assertEqual(o["reconstruction"]["worst_case_target_error_v"],"3/8")
        # Equal numerical radii do not merge separate declared sources.
        p["reconstruction"]["shared_error_terms"]=[
            {"term_id":"first","radius_v":"1/2","loadings":[{"fit_id":"a","factor":1}]},
            {"term_id":"second","radius_v":"1/2","loadings":[{"fit_id":"b","factor":1}]}]
        o=audit(p)
        self.assertEqual(o["reconstruction"]["shared_term_error_v"],"1")
        self.assertEqual(o["reconstruction"]["worst_case_target_error_v"],"9/8")

    def test_no_duplicate_term_and_no_held_loadings(self):
        p=plan(1)
        p["reconstruction"]={"max_target_error_v":"2","weights":[
              {"fit_id":"a","weight":3,"max_abs_error_v":0},
              {"fit_id":"b","weight":-1,"max_abs_error_v":0}]}
        term={"term_id":"scope","radius_v":1,"loadings":[{"fit_id":"a","factor":1}]}
        for terms in ([],[term,term],[{**term,"loadings":[{"fit_id":"h","factor":1}]}],
                      [{**term,"loadings":term["loadings"]*2}],[{**term,"radius_v":-1}],
                      [{**term,"loadings":[{"fit_id":"a","factor":[-1,1]}]}]):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                audit({**p,"reconstruction":{**p["reconstruction"],"shared_error_terms":terms}})

    def test_strict_schema_and_live_cli(self):
        p=plan()
        for field,bad in (("q",True),("id","a"),("i",0.5)):
            broken=deepcopy(p)
            broken["target"][field]=bad
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit(broken)
        with TemporaryDirectory() as folder:
            path=Path(folder)/"plan.json"
            raw=json.dumps(p).encode()
            path.write_bytes(raw)
            tool=Path(__file__).resolve().parents[1]/"tools/audit_passive_epoch_design.py"
            cmd=[sys.executable,str(tool),str(path),"--expected-sha256",sha256(raw).hexdigest()]
            r=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual(r.returncode,1)
            self.assertEqual(json.loads(r.stdout)["status"],"HOLD")
            path.write_bytes(raw+b" ")
            r=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual(r.returncode,2)
            self.assertEqual(json.loads(r.stdout)["status"],"INVALID")
