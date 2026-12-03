from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools import audit_affine_voltage_slew_energy as new
from tools import audit_paired_voltage_slew_energy as old

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_affine_voltage_slew_energy.py"


def trace(rows, cap=2):
    return {"samples": rows, "max_adjacent_gap_s": cap}


def arm(v, i=None, cap=2):
    return {"current": trace(i if i is not None else [[0,0],[2,0]],cap),
            "voltage": trace(v,cap)}


def run(a,b,caps=None,end=2,fn=new.audit):
    receipt = dict(time_basis="EXTERNALLY_ESTABLISHED_COMMON_CLOCK",window_s=[0,end],
                   arm_a=a,arm_b=b,slope_caps_a_per_s=caps or [1,1])
    seal=old.policy_sha256(receipt["slope_caps_a_per_s"])
    return fn(receipt,expected_policy_sha256=seal), receipt, seal


class TestAffineSlew(unittest.TestCase):
    def test_exact_crossing_attainable_better_than_pointwise_enclosure(self):
        a=arm([[0,0],[2,0]])
        b=arm([[0,-1],[1,0],[2,1]])
        result,_,_=run(a,b)
        self.assertEqual(result["b_minus_a_signed_energy_bounds_j"],["-1/4","1/4"])
        self.assertEqual(result["arms"]["arm_b"]["strict_voltage_crossing_count"],1)
        self.assertEqual(run(a,b,fn=old.audit)[0]["status"],"HOLD")

    def test_nonaffine_gap_and_endpoint_contradiction(self):
        a=arm([[0,0],[2,0]])
        b=arm([[0,-1],[1,1],[2,1]])
        self.assertEqual(run(a,b)[0]["arms"]["arm_b"]["status"],
                         "HOLD_VOLTAGE_NOT_AFFINE_ON_CURRENT_ADJACENCY")
        b=arm([[0,-1],[2,1]], [[0,0],[2,4]])
        self.assertEqual(run(a,b)[0]["arms"]["arm_b"]["status"],
                         "HOLD_ANCHORS_CONTRADICT_SLEW_CAP")
        b=arm([[0,-1],[2,1]],cap=1)
        self.assertEqual(run(a,b)[0]["arms"]["arm_b"]["status"],"HOLD_ORIGINAL_VOLTAGE_GAP")

    def test_split_at_genuine_anchor_and_unchanged_fixed_sign(self):
        a=arm([[0,0],[2,0]])
        b=arm([[0,1],[1,2],[2,1]],[[0,0],[1,1],[2,1]])
        lo=run(a,b)[0]["b_minus_a_signed_energy_bounds_j"]
        self.assertEqual(lo,run(a,b,fn=old.audit)[0]["b_minus_a_signed_energy_bounds_j"])
        data=run(a,arm([[0,-1],[2,2]],[[0,3],[2,3]]),[0,0])[0]
        self.assertEqual(data["b_minus_a_signed_energy_bounds_j"],["3","3"])

    def test_cli(self):
        a=arm([[0,0],[2,0]])
        b=arm([[0,-1],[2,1]])
        ans,raw,pin=run(a,b)
        p=subprocess.run([sys.executable,str(FILE),"--expected-policy-sha256",pin],
                         input=json.dumps(raw),capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout),ans)
        raw["slope_caps_a_per_s"]=[0,1]
        p=subprocess.run(p.args,input=json.dumps(raw),capture_output=True,text=True)
        self.assertEqual(p.returncode,2)
        self.assertIn("SHA-256",p.stderr)

    def test_independent_grid_slope_enumerations(self):
        rng=random.Random(26047)
        for _ in range(250):
            width=8
            # Even positive-slope length and integer primitive vertex align
            # both optimal switching locations with the independent unit grid.
            q=rng.choice((0,2,4,6,8))
            k=rng.randint(1,3)
            a=rng.randint(-10,10)
            b=a+k*(2*q-width)
            m=rng.choice((-3,-2,-1,1,2,3))
            z=rng.randint(-3,11)
            v=[m*(t-z) for t in range(width+1)]
            possible=[]
            for plus in combinations(range(width),q):
                current=a
                e=Q(0)
                for t in range(width):
                    delta=k if t in plus else -k
                    # Integrate explicit polynomial (v[t]+m*u)(I+delta*u).
                    e+=v[t]*current+Q(m*current+v[t]*delta,2)+Q(m*delta,3)
                    current+=delta
                self.assertEqual(current,b)
                possible.append(e)
            y=arm([[0,v[0]],[8,v[8]]],[[0,a],[8,b]],cap=8)
            actual=run(y,y,[k,k],8)[0]["arms"]["arm_a"]["signed_energy_bounds_j"]
            self.assertEqual(tuple(map(Q,actual)),(min(possible),max(possible)))


if __name__=="__main__":
    unittest.main()
