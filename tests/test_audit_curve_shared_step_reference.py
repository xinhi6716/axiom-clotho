from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_curve_shared_step_reference import evaluate


def spec(**kw):
    return dict(dict(voltage_window=[0,1], transition_interval=[0,1], before_a=0,
                     after_a=1, candidate=[[0,0],[1,1]], baseline=[[0,"1/4"],[1,"1/4"]]), **kw)


class SharedStep(unittest.TestCase):
    def test_interior_root_not_corners(self):
        r = evaluate(spec())
        self.assertEqual(r["candidate_minus_baseline_mae_bounds_a"], ["-5/16","1/4"])
        self.assertEqual((r["minimum_at_v"], r["maximum_at_v"]), ("1/4","1"))
        self.assertEqual(r["status"], "UNRESOLVED")

    def test_restricted_bounds_or_single_point(self):
        r = evaluate(spec(transition_interval=["1/7","1/3"]))
        self.assertEqual(r["candidate_minus_baseline_mae_bounds_a"], ["-5/16","-59/196"])
        self.assertEqual(r["status"], "CANDIDATE_ROBUST")
        r = evaluate(spec(transition_interval=["1/2","1/2"]))
        self.assertEqual(r["candidate_minus_baseline_mae_bounds_a"], ["-1/4","-1/4"])
        self.assertEqual(r["minimum_at_v"], "1/2")

    def test_same_continuous_curve_models_against_shared_step(self):
        # Same predictions can favor linear under a sparse interpolated
        # reference, while a single-step shape assumption yields these bounds.
        r = evaluate(spec(baseline=[[0,0],["9/20",0],["11/20",1],[1,1]]))
        self.assertEqual(r["candidate_minus_baseline_mae_bounds_a"], ["0","9/40"])
        self.assertEqual((r["minimum_at_v"],r["maximum_at_v"]), ("0","1/2"))
        self.assertEqual(r["status"], "UNRESOLVED")

    def test_sign_flip_when_arms_swap(self):
        p = spec(candidate=[[0,-1],["1/3",2],[1,1]], baseline=[[0,1],[1,0]],
                 transition_interval=["1/9","6/7"])
        r = evaluate(p)
        rr = evaluate(dict(p, candidate=p["baseline"], baseline=p["candidate"]))
        l,h = map(F,r["candidate_minus_baseline_mae_bounds_a"])
        self.assertEqual(list(map(F,rr["candidate_minus_baseline_mae_bounds_a"])),[-h,-l])

    def test_decreasing_step_and_exact_tie(self):
        p = spec(before_a=1, after_a=0, candidate=[[0,1],[1,0]])
        self.assertEqual(evaluate(p)["candidate_minus_baseline_mae_bounds_a"], ["-5/16","1/4"])
        r = evaluate(dict(p, baseline=p["candidate"]))
        self.assertEqual(r["status"], "TIE")
        self.assertEqual((r["minimum_at_v"],r["maximum_at_v"]), ("0","0"))

    def test_malformed_and_pin(self):
        for bad in (spec(transition_interval=[-1,0]), spec(before_a=1),
                    spec(candidate=[[0,None],[1,1]]), spec(voltage_window=[1,1]),
                    spec(candidate=[[0,0],[0,1],[1,1]]), spec(unknown=0)):
            with self.subTest(spec=bad), self.assertRaises(ValueError):
                evaluate(bad)
        tool = Path(__file__).resolve().parents[1] / "tools/audit_curve_shared_step_reference.py"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plan.json"
            raw = json.dumps(spec()).encode()
            p.write_bytes(raw)
            cmd = [sys.executable,str(tool),str(p),"--expected-spec-sha256"]
            r = subprocess.run(cmd + [sha256(raw).hexdigest()], capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads(r.stdout)["minimum_at_v"],"1/4")
            self.assertNotEqual(subprocess.run(cmd + ["0"*64],capture_output=True).returncode,0)
