from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_terminal_outcomeblind_pair as app


ROOT=Path(__file__).resolve().parents[1]


def pack(x):
    b=json.dumps(x,sort_keys=True,separators=(",",":")).encode()
    return b,sha256(b).hexdigest()


def fixture(n=9):
    p={"fixture_signature_sha256":"a"*64,"clock_basis":app.BASIS,
       "clock_receipt_sha256":"b"*64,"alpha":"1/10","hard_budget_v":"3/200",
       "planned_cluster_ids":[f"w{i}" for i in range(n)],
       "window_s":["0","4"],"max_gap_a_s":"1","max_gap_b_s":"1","max_abs_integral_vs":"1/10"}
    s={"fixture_signature_sha256":"a"*64,
       "evidence":[{"cluster_id":i,"status":"QUALIFIED","upper_residual_v":"1/100"}
                   for i in p["planned_cluster_ids"]]}
    r={"fixture_signature_sha256":"a"*64,"clock_receipt_sha256":"b"*64,
       "trace_a_sha256":"c"*64,"trace_b_sha256":"d"*64}
    for k in ("observed_a","observed_b"):
        r[k]=[{"t_s":str(i),"voltage_v":["1/5","1/5"]} for i in range(5)]
    return p,s,r


def run(p,s,r):
    return app.audit(*pack(p),*pack(s),*pack(r))


class TestBlindPair(unittest.TestCase):
    def test_full_waveform_not_equal_average(self):
        p,s,r=fixture()
        out=run(p,s,r)
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["shams"]["threshold_v"],"1/100")
        for i,v in enumerate(["1/5","11/50","1/5","9/50","1/5"]):
            r["observed_b"][i]["voltage_v"]=[v,v]
        out=run(p,s,r)
        self.assertEqual(out["status"],"FAIL")
        self.assertEqual(out["voltage_pair"]["linf_v"],["1/50","1/50"])
        self.assertEqual(out["voltage_pair"]["abs_integral_vs"],["1/25","1/25"])

    def test_independent_area_budget_can_disqualify_small_peaks(self):
        p,s,r=fixture()
        p["max_abs_integral_vs"]="1/100"
        for row in r["observed_b"]:
            row["voltage_v"]=["41/200","41/200"]
        result=run(p,s,r)
        self.assertEqual(result["status"],"FAIL")
        self.assertEqual(result["voltage_pair"]["linf_v"],["1/200","1/200"])
        self.assertEqual(result["voltage_pair"]["abs_integral_vs"],["1/50","1/50"])

    def test_uncertain_tubes_and_missing_support_are_not_pass(self):
        p,s,r=fixture()
        r["observed_b"][2]["voltage_v"]=["1/5","11/50"]
        out=run(p,s,r)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["voltage_pair"]["linf_v"],["0","1/50"])
        r["observed_b"].pop(2)
        out=run(p,s,r)
        self.assertEqual(out["status"],"HOLD")
        self.assertIsNone(out["voltage_pair"]["linf_v"])

    def test_sham_insufficiency_or_budget_cannot_be_overridden_by_pair(self):
        p,s,r=fixture(8)
        result=run(p,s,r)
        self.assertEqual(result["reason"],"SHAM_THRESHOLD_NOT_RELEASED")
        self.assertNotIn("voltage_pair",result)
        p,s,r=fixture()
        s["evidence"][0]["upper_residual_v"]="1/50"
        result=run(p,s,r)
        self.assertEqual(result["status"],"HOLD")
        self.assertEqual(result["shams"]["candidate_threshold_v"],"1/50")
        self.assertIsNone(result["shams"]["threshold_v"])

    def test_fixed_clock_provenance_and_no_outcomes(self):
        p,s,r=fixture()
        r["outcome_a"]=1
        with self.assertRaises(ValueError):
            run(p,s,r)
        r.pop("outcome_a")
        r["trace_b_sha256"]=r["trace_a_sha256"]
        with self.assertRaises(ValueError):
            run(p,s,r)
        p,s,r=fixture()
        r["clock_receipt_sha256"]="f"*64
        with self.assertRaises(ValueError):
            run(p,s,r)

    def test_live_cli_accepts_exact_bytes_and_holds_mutation(self):
        args=[pack(x) for x in fixture()]
        with TemporaryDirectory() as d:
            files=[Path(d)/name for name in ("plan","sham","pair")]
            cli=[sys.executable,str(ROOT/"tools/audit_terminal_outcomeblind_pair.py"),*map(str,files)]
            for name,path,(raw,digest) in zip(("plan","sham","pair"),files,args):
                path.write_bytes(raw)
                cli.extend(["--expected-"+name+"-sha256",digest])
            yes=subprocess.run(cli,text=True,capture_output=True,check=False)
            self.assertEqual(yes.returncode,0,yes.stdout)
            files[1].write_bytes(args[1][0]+b" ")
            no=subprocess.run(cli,text=True,capture_output=True,check=False)
            self.assertEqual(no.returncode,2,no.stdout)
            self.assertEqual(json.loads(no.stdout)["status"],"HOLD")
