from fractions import Fraction as F
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_boxcar_terminal_mean import audit


ROOT = Path(__file__).resolve().parents[1]


def mean(points, a, b):
    total = 0
    for (x, vx), (y, vy) in zip(points, points[1:]):
        p, q = max(a,x), min(b,y)
        if p < q:
            vp = vx+F(p-x,y-x)*(vy-vx)
            vq = vx+F(q-x,y-x)*(vy-vx)
            total += (q-p)*(vp+vq)/2
    return total/(b-a)


def oracle(drive, ref, a, b, lo, hi):
    cuts = sorted({lo,hi} | {v-q for v in (a,b) for q,_ in ref if lo < v-q < hi})
    dmean = mean(drive,a,b)
    def v(offset):
        return dmean - mean(ref,a-offset,b-offset)
    found = [(v(t),t) for t in cuts]
    for p,q in zip(cuts,cuts[1:]):
        # Recover polynomial coefficients from three function values, rather
        # than using the implementation's endpoint-value derivative.
        x,y,z = v(p),v((p+q)/2),v(q)
        a2 = 2*(z+x-2*y)
        a1 = z-x-a2
        if a2:
            u = -a1/(2*a2)
            if 0 < u < 1:
                found.append((v(p+u*(q-p)),p+u*(q-p)))
    return (min(found),max(found,key=lambda x:(x[0],-x[1])))


def input_receipt():
    return dict(drive_samples=[[0,2],[8,2]],reference_samples=[[0,0],[2,0],[4,2],[6,0],[8,0]],
                aperture_s=[3,5],offset_s=[-1,1],max_adjacent_gap_s=8)


class TestBoxcarTerminalMean(unittest.TestCase):
    def test_critical_offset_at_interior_stationary_point(self):
        out = audit(input_receipt())
        self.assertEqual(out["terminal_mean_v"],["1/2","1"])
        self.assertEqual(out["reference_mean_v"],["1","3/2"])
        self.assertEqual(out["offset_witness_s"],["0","-1"])
        self.assertEqual(out["candidate_count"],3)

    def test_signed_time_offset_and_fixed_offset_supported(self):
        p = input_receipt()
        p["drive_samples"] = [[0,1],[10,2]]
        p["reference_samples"] = [[0,0],[10,1]]
        p["max_adjacent_gap_s"] = 10
        self.assertEqual(audit(p)["terminal_mean_v"],["9/10","11/10"])
        p["offset_s"] = ["1/2","1/2"]
        out = audit(p)
        self.assertEqual(out["terminal_mean_v"],["21/20","21/20"])
        self.assertEqual(out["offset_witness_s"],["1/2","1/2"])

    def test_required_full_trace_support_and_no_bridge_over_gaps(self):
        p = input_receipt()
        p["aperture_s"] = [0,2]
        self.assertEqual(audit(p)["unsupported_traces"],["REFERENCE"])
        p["aperture_s"] = [3,5]
        p["drive_samples"] = [[i,2] for i in range(9)]
        p["reference_samples"] = [[0,0],[2,0],[3,0],[6,0],[8,0]]
        p["max_adjacent_gap_s"] = 2
        held = audit(p)
        self.assertEqual(held["unsupported_traces"],["REFERENCE"])
        self.assertNotIn("terminal_mean_v",held)
        # Original gap (3,6) only touches, but doesn't overlap this aperture.
        p["aperture_s"],p["offset_s"] = [6,8],[0,0]
        self.assertEqual(audit(p)["status"],"BOUNDED")

    def test_against_independent_exact_polynomial_fit(self):
        rand = random.Random(117)
        for _ in range(220):
            drive = [[0,rand.randrange(-9,10)]] + [[i,rand.randrange(-9,10)] for i in [2,5,9,12]]
            ref = [[0,rand.randrange(-9,10)]] + [[i,rand.randrange(-9,10)] for i in [1,3,4,8,10,12]]
            a,b = F(rand.randrange(4,11),2),F(rand.randrange(12,18),2)
            lo,hi = F(rand.randrange(-4,1),2),F(rand.randrange(0,5),2)
            bounds = oracle(drive,ref,a,b,lo,hi)
            p = dict(drive_samples=drive,reference_samples=ref,aperture_s=list(map(str,[a,b])),
                     offset_s=list(map(str,[lo,hi])),max_adjacent_gap_s=9)
            out = audit(p)
            self.assertEqual(out["terminal_mean_v"], [str(x[0]) for x in bounds])
            self.assertEqual(out["offset_witness_s"], [str(x[1]) for x in bounds])

    def test_invalid_exact_and_live_cli(self):
        p = input_receipt()
        p["offset_s"] = [0.5,1]
        with self.assertRaises(ValueError):
            audit(p)
        p["offset_s"] = [1,0]
        with self.assertRaises(ValueError):
            audit(p)
        with TemporaryDirectory() as d:
            path = Path(d)/"receipt.json"
            cmd = [sys.executable,str(ROOT/"tools/audit_wgfmu_boxcar_terminal_mean.py"),str(path)]
            path.write_text(json.dumps(input_receipt()))
            ok = subprocess.run(cmd,capture_output=True,text=True,check=False)
            self.assertEqual(ok.returncode,0,ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["terminal_mean_v"],["1/2","1"])
            path.write_text('{"aperture_s":[3,5],"aperture_s":[0,1]}')
            hold = subprocess.run(cmd,capture_output=True,text=True,check=False)
            self.assertEqual(hold.returncode,2)
            self.assertEqual(json.loads(hold.stdout)["status"],"HOLD")
