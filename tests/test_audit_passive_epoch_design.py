from copy import deepcopy
from fractions import Fraction
from itertools import combinations_with_replacement, product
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

    def test_independent_loading_intervals_do_not_cancel_like_fixed_equal_loadings(self):
        p=plan(1)
        p["target"]=row("t",1,0,1)
        p["held_passive"]=[row("h",1,0,1)]
        p["reconstruction"]={"max_target_error_v":"1/8","weights":[
            {"fit_id":"a","weight":-1,"max_abs_error_v":"1/16"},
            {"fit_id":"b","weight":1,"max_abs_error_v":"1/16"}],
            "shared_error_terms":[{"term_id":"offset","radius_v":"1/2","loadings":[
                {"fit_id":i,"factor_lo":"3/4","factor_hi":"5/4"} for i in ("a","b")]}]}
        out=audit(p)
        r=out["reconstruction"]
        self.assertEqual(out["hold_reasons"],["FROZEN_WEIGHT_ERROR_EXCEEDS_TARGET_LIMIT"])
        self.assertEqual(r["error_scope"],"DECLARED_CARTESIAN_RESIDUALS_AND_BOUNDED_SIGNED_COMMON_LOADINGS")
        self.assertEqual(r["shared_terms"]["offset"],{"radius_v":"1/2",
            "signed_target_loading_lo":"-1/2","signed_target_loading_hi":"1/2",
            "worst_case_error_v":"1/4"})
        self.assertEqual(r["worst_case_target_error_v"],"3/8")
        p["reconstruction"]["max_target_error_v"]="3/8"
        self.assertEqual(audit(p)["status"],"DESIGN_READY")

    def test_interval_bounds_agree_with_explicit_independent_joint_corners(self):
        p=plan(1)
        # (3, -1, 0) reconstructs the target; unused c is independently loaded.
        fit_names = ("a", "b", "c")
        weights = (3, -1, 0)
        residuals = (Fraction("1/8"), Fraction("1/16"))
        r1, r2 = Fraction("1/2"), Fraction("1/3")
        ranges = [pair for pair in combinations_with_replacement(range(-2,3),2) if pair!=(0,0)]
        fixed = {"term_id":"fixed","radius_v":str(r2),"loadings":[{"fit_id":"b","factor":-2}]}
        for left,right in product(ranges,repeat=2):
            uncertain = {"term_id":"box","radius_v":str(r1),"loadings":[
                {"fit_id":name,"factor_lo":bounds[0],"factor_hi":bounds[1]}
                for name,bounds in zip(fit_names,(left,right,(-2,2)))]}
            p["reconstruction"]={"max_target_error_v":12,"weights":[
                {"fit_id":n,"weight":w,"max_abs_error_v":str(e)}
                for n,w,e in zip(fit_names,weights,residuals)],
                "shared_error_terms":[fixed, uncertain]}
            reconstructed = audit(p)["reconstruction"]
            corners = [3*a-b for a,b in product(left,right)]
            low, high = min(corners), max(corners)
            box = reconstructed["shared_terms"]["box"]
            self.assertEqual((box["signed_target_loading_lo"],box["signed_target_loading_hi"]),
                             (str(low),str(high)))
            worst = max(abs((3*a-b)*x+2*y+3*u-v) for a,b,x,y,u,v in product(
                left,right,(-r1,r1),(-r2,r2),(-residuals[0],residuals[0]),
                (-residuals[1],residuals[1])))
            self.assertEqual(reconstructed["worst_case_target_error_v"],str(worst))

    def test_malformed_intervals_cannot_downgrade_bounds(self):
        p=plan(1)
        for bad in ({"factor_lo":1}, {"factor_hi":3}, {"factor_lo":1,"factor_hi":-1},
                    {"factor_lo":False,"factor_hi":1},{"factor_lo":0,"factor_hi":0},
                    {"factor_lo":0,"factor_hi":1,"factor":1},
                    {"factor_lo":"NaN","factor_hi":1}):
            p["reconstruction"]={"max_target_error_v":0,"weights":[],
                "shared_error_terms":[{"term_id":"box","radius_v":0,
                                       "loadings":[{"fit_id":"a",**bad}]}]}
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                audit(p)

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
