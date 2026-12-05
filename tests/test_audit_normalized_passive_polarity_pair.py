from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_normalized_passive_polarity_pair import FULL_ROSTER, audit
from tools.prepare_dual_channel_si_trace import HEADER,normalize

def digest(data):
    return sha256(data).hexdigest()

def fixture(wrong=False, mode="AVG", missing=False):
    h=",".join(HEADER)+"\n"
    v=(h+"p,ep,tp,AVG,VCH,0,ns,200,mV\n"+f"n,en,tn,{mode},VCH,0,ns,-200,mV\n").encode()
    val=2 if wrong else 2000
    i=(h+f"p,ep,tp,AVG,ICH,1,ns,{val},nA\n"+
       ("" if missing else f"n,en,tn,{mode},ICH,1,ns,{-val},nA\n")).encode()
    p={"voltage":{"channel":"VCH","orientation":1,"sha256":digest(v)},
       "current":{"channel":"ICH","orientation":1,"sha256":digest(i)},
       "samples":[dict(sample_id="p",event_id="ep",trigger_id="tp",mode="AVG"),
                  dict(sample_id="n",event_id="en",trigger_id="tn",mode=mode)]}
    pin=digest(json.dumps(p).encode())
    report={**normalize(p,v,i),"plan_sha256":pin}
    plan={"si_plan_sha256":pin,"pairs":[{"id":"r100","positive":"p","negative":"n",
          "reference_ohm":[99900,100100],"voltage_radius_V":"0.001","current_radius_A":"0.00000003",
          "residual_tol_A":"0.00000005","even_tol_A":"0.00000005","odd_tol_A":"0.00000005"}]}
    return plan,report


class PairedPolarity(unittest.TestCase):
    def test_mixed_units_and_signed_ohmic_control(self):
        p,r=fixture()
        result=audit(p,r)
        self.assertEqual(result["status"],"PASS")
        d=result["pairs"][0]["components"]
        self.assertEqual(list(map(Q,d["positive"]["bounds_A"])),
                         [Q(197,10**8)-Q(201,10**3*99900),Q(203,10**8)-Q(199,10**3*100100)])
        self.assertEqual(list(map(Q,d["negative"]["bounds_A"])),
                         [-Q(d["positive"]["bounds_A"][1]),-Q(d["positive"]["bounds_A"][0])])

    def test_sharp_shared_r_against_exact_corner_oracle(self):
        p,r=fixture()
        for vplus,vminus,iplus,iminus in product(("1/5","1/4"),("-1/4","-1/5"),
                                                  ("1/500000","1/400000"),("-1/400000","-1/500000")):
            for row,v,i in zip(r["samples"],(vplus,vminus),(iplus,iminus),strict=True):
                row["voltage"]["value_si"]=v
                row["current"]["value_si"]=i
            result=audit(p,r)["pairs"][0]["components"]
            diffs={k:[] for k in result}
            boxes=[(Q(vplus)-Q(1,1000),Q(vplus)+Q(1,1000)),
                   (Q(vminus)-Q(1,1000),Q(vminus)+Q(1,1000)),
                   (Q(iplus)-Q(3,10**8),Q(iplus)+Q(3,10**8)),
                   (Q(iminus)-Q(3,10**8),Q(iminus)+Q(3,10**8)),(99900,100100)]
            for v1,v2,i1,i2,ohms in product(*boxes):
                a,b=i1-v1/ohms,i2-v2/ohms
                for k,q in zip(diffs,(a,b,(a+b)/2,(a-b)/2),strict=True):diffs[k].append(q)
            for k,v in diffs.items(): self.assertEqual(list(map(Q,result[k]["bounds_A"])),[min(v),max(v)])

    def test_common_resistor_error_cancels_even_residual_at_matched_voltage(self):
        p,r=fixture();p["pairs"][0].update(voltage_radius_V=0,current_radius_A=0)
        result=audit(p,r)["pairs"][0]["components"]
        self.assertEqual(result["even"]["bounds_A"],["0","0"])
        self.assertNotEqual(result["positive"]["bounds_A"],["0","0"])

    def test_wrong_unit_scale_missing_and_mode_hold(self):
        self.assertEqual(audit(*fixture(wrong=True))["status"],"HOLD")
        self.assertEqual(audit(*fixture(missing=True))["pairs"][0]["status"],"HOLD_MISSING_CHANNEL")
        self.assertEqual(audit(*fixture(mode="POINT"))["pairs"][0]["status"],"HOLD_MODE_DISAGREEMENT")
        p,r=fixture();p["pairs"][0]["voltage_radius_V"]="1/5"
        self.assertEqual(audit(p,r)["pairs"][0]["status"],"HOLD_UNSUPPORTED_POLARITY")

    def test_forged_status_plan_and_duplicate_pair_rejected(self):
        p,r=fixture()
        bad=deepcopy(r);bad["matched_samples"]=1
        for a,b in ((p,bad),({**p,"si_plan_sha256":"0"*64},r),
                    ({**p,"pairs":[p["pairs"][0],{**p["pairs"][0],"id":"duplicate"}]},r)):
            with self.assertRaises(ValueError):audit(a,b)

    def test_full_roster_cannot_pass_with_unassigned_missing_or_present_records(self):
        p,r=fixture()
        complete=audit(dict(p,roster_policy=FULL_ROSTER),r)
        self.assertEqual((complete["status"],complete["roster_status"]),("PASS","FULL_NORMALIZED_ROSTER"))
        for present in (False,True):
            extra=deepcopy(r["samples"][0])
            extra.update(sample_id="omitted", event_id="ep2", trigger_id="tp2")
            if not present:
                extra.update(current=None,current_minus_voltage_tag_s=None,status="MISSING_CURRENT")
            with self.subTest(present=present):
                changed=dict(r,samples=[extra,*r["samples"]],expected_samples=3,
                             matched_samples=2+present,status="MATCHED" if present else "HOLD")
                legacy=audit(p,changed)
                self.assertEqual((legacy["status"],legacy["roster_policy"]),("PASS","SELECTED_PAIRS_ONLY"))
                result=audit(dict(p,roster_policy=FULL_ROSTER),changed)
                self.assertEqual(result["status"],"HOLD")
                self.assertEqual(result["roster_status"],"HOLD_UNPAIRED_NORMALIZED_SAMPLES")
                self.assertEqual(result["unused_normalized_sample_ids"],["omitted"])
                self.assertEqual(result["pairs"][0]["status"],"PASS")
        with self.assertRaisesRegex(ValueError,"unsupported frozen"):
            audit(dict(p,roster_policy=True),r)

    def test_strict_roster_still_holds_for_paired_missing_channel(self):
        p,r=fixture(missing=True)
        result=audit(dict(p,roster_policy=FULL_ROSTER),r)
        self.assertEqual(result["roster_status"],"FULL_NORMALIZED_ROSTER")
        self.assertEqual(result["status"],"HOLD")
        self.assertEqual(result["pairs"][0]["status"],"HOLD_MISSING_CHANNEL")

    def test_cli_dual_byte_pins(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory() as td:
            a,b=Path(td)/"p.json",Path(td)/"r.json"
            a.write_text(json.dumps(p));b.write_text(json.dumps(r))
            cmd=[sys.executable,"-m","tools.audit_normalized_passive_polarity_pair",str(a),str(b),
                 "--expected-plan-sha256",digest(a.read_bytes()),"--expected-receipt-sha256",digest(b.read_bytes())]
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,0)
            b.write_bytes(b.read_bytes()+b" ")
            out=subprocess.run(cmd,capture_output=True)
            self.assertEqual(out.returncode,2)
            self.assertEqual(out.stdout,b"")


if __name__=="__main__":
    unittest.main()
