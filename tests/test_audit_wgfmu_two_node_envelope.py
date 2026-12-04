from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_two_node_envelope import audit

TOOL = Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_two_node_envelope.py"


def sample(t, lo, hi=None):
    return {"t_s":str(t), "voltage_v":[str(lo),str(lo if hi is None else hi)]}


def case():
    return {"drive_samples":[sample(0,-2,-1), sample(10,-1,0)],
            "reference_samples":[sample(0,-1,0), sample(5,3,4), sample(10,1,2)],
            "evaluation_times_s":["5"], "common_offset_s":["-2","2"],
            "path_drop_v":["-1/10","1/5"],"drive_max_gap_s":"10","reference_max_gap_s":"5"}


def eval_brute(samples, t, gap):
    for x,a,b in samples:
        if x == t:
            return a,b
    for (x,a,b),(y,c,d) in zip(samples, samples[1:]):
        if x < t < y and y-x <= gap:
            return ((y-t)*a+(t-x)*c)/(y-x), ((y-t)*b+(t-x)*d)/(y-x)
    return None


def ref_brute(samples, lo, hi, gap):
    ts = sorted({lo,hi}|{x for x,_,_ in samples if lo <= x <= hi})
    midpoints = [(a+b)/2 for a,b in zip(ts,ts[1:])]
    v = [eval_brute(samples,t,gap) for t in ts+midpoints]
    return None if None in v else (min(x[0] for x in v),max(x[1] for x in v))


class TestTerminalEnvelope(unittest.TestCase):
    def test_signed_interior_reference_maximum(self):
        p = audit(case())["points"][0]
        self.assertEqual(p["reference_support_s"],["3","7"])
        self.assertEqual(p["reference_voltage_v"],["7/5","4"])
        self.assertEqual(p["drive_voltage_v"],["-3/2","-1/2"])
        self.assertEqual(p["dut_voltage_v"],["-57/10","-9/5"])

    def test_gap_support_and_offset_direction(self):
        d=case()
        d["reference_max_gap_s"]="4"
        self.assertEqual(audit(d)["status"],"HOLD")
        d["common_offset_s"]=["0","0"]
        self.assertEqual(audit(d)["status"],"PASS")
        d["common_offset_s"]=["-2","-2"]
        self.assertEqual(audit(d)["status"],"HOLD")
        d["reference_max_gap_s"]="5"
        p=audit(d)["points"][0]
        self.assertEqual(p["reference_support_s"],["7","7"])
        self.assertEqual(p["reference_voltage_v"],["11/5","16/5"])
        d["evaluation_times_s"]=["5","10"]
        out=audit(d)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual([x["status"] for x in out["points"]],["PASS","HOLD"])

    def test_original_knots_with_no_connected_segment(self):
        d=case()
        d["drive_max_gap_s"]="1"
        d["evaluation_times_s"]=["0","1","10"]
        d["common_offset_s"]=["0","0"]
        self.assertEqual([x["status"] for x in audit(d)["points"]],["PASS","HOLD","PASS"])

    def test_random_exact_piecewise_partition(self):
        rng=Random(3415)
        for _ in range(450):
            def make_trace():
                times=sorted(rng.sample(range(-5,12),rng.randint(1,8)))
                values=[]
                for t in times:
                    lo=rng.randrange(-9,9)
                    values.append((Q(t),Q(lo),Q(lo+rng.randrange(6))))
                return values
            a,b=make_trace(),make_trace()
            t=Q(rng.randrange(-10,21),2)
            dl,dh=sorted(Q(rng.randrange(-8,9),2) for _ in range(2))
            pl,ph=sorted(Q(rng.randrange(-8,9),5) for _ in range(2))
            ag,bg=(Q(rng.randrange(1,9)) for _ in range(2))
            data=dict(drive_samples=[sample(*x) for x in a],reference_samples=[sample(*x) for x in b],
                      evaluation_times_s=[str(t)],common_offset_s=list(map(str,(dl,dh))),
                      path_drop_v=list(map(str,(pl,ph))),drive_max_gap_s=str(ag),reference_max_gap_s=str(bg))
            p=audit(data)["points"][0]
            drive=eval_brute(a,t,ag)
            ref=ref_brute(b,t-dh,t-dl,bg)
            expected=None if drive is None or ref is None else (drive[0]-ref[1]-ph,drive[1]-ref[0]-pl)
            self.assertEqual(p["reference_voltage_v"],None if ref is None else list(map(str,ref)))
            self.assertEqual(p["dut_voltage_v"],None if expected is None else list(map(str,expected)))

    def test_reject_ambiguous_schema_and_cli_byte_mutation(self):
        d=case()
        d["path_drop_v"]=["2","1"]
        with self.assertRaises(ValueError):
            audit(d)
        d=case()
        d["reference_samples"].insert(0,sample(0,1))
        with self.assertRaises(ValueError):
            audit(d)
        d=case()
        d["evaluation_times_s"]=["5","5"]
        with self.assertRaises(ValueError):
            audit(d)
        with TemporaryDirectory() as temp:
            path=Path(temp)/"trace.json"
            raw=json.dumps(case()).encode()
            path.write_bytes(raw)
            argv=[sys.executable,str(TOOL),str(path),"--expected-sha256",sha256(raw).hexdigest()]
            out=subprocess.run(argv,text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(out.stdout)["status"],"PASS")
            path.write_bytes(raw+b" ")
            out=subprocess.run(argv,text=True,capture_output=True,check=False)
            self.assertEqual(out.returncode,2)
            self.assertEqual(json.loads(out.stdout)["status"],"HOLD")


if __name__ == "__main__":
    unittest.main()
