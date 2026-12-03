import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_paired_curve_quadratic_margin import audit

TOOL = Path(__file__).resolve().parents[1]/"tools"/"audit_paired_curve_quadratic_margin.py"


def row(a,u,b,v,w=1):
    return dict(zip(("residual_a","loading_a","residual_b","loading_b","weight"),
                    map(str,(a,u,b,v,w))))


def packed(bands, rows):
    raw = json.dumps({"support": [[str(l),str(r)] for l,r in bands],
                      "rows": {str(i):r for i,r in enumerate(rows)}}).encode()
    return raw, hashlib.sha256(raw).hexdigest()


class PairedCurveQuadraticMarginTests(unittest.TestCase):
    def test_coherent_sse_and_no_hold_refit(self):
        rows = [row(1,1,2,1),row(-1,1,2,1)]
        tight = audit(*packed([("-0.25","0.25")], rows))
        broad = audit(*packed([(-2,2)], rows))
        self.assertEqual(tight["margin_support"], [["4","8"]])
        self.assertEqual(tight["possible"], {"a_strictly_lower": True, "b_strictly_lower":False,"tie":False})
        self.assertEqual(broad["margin_support"], [["-10","22"]])
        self.assertEqual(broad["fits_performed"], 0)

    def test_two_orders_without_tie(self):
        result = audit(*packed([(-2,-1),(1,2)], [row(1,-1,1,1)]))
        self.assertEqual(result["margin_support"], [["-8","-4"],["4","8"]])
        self.assertEqual(result["possible"], {"a_strictly_lower": True, "b_strictly_lower":True,"tie":False})

    def test_vertex_and_image_union(self):
        result = audit(*packed([(-2,-1),(0,2),(3,3)], [row(0,0,1,2,2)]))
        self.assertEqual(result["margin_support"], [["2","50"],["98","98"]])
        self.assertEqual(result["minimum"], {"margin":"2","displacement":"-1"})
        result = audit(*packed([(-1,1)], [row(0,0,1,3)]))
        self.assertEqual(result["minimum"], {"margin":"0","displacement":"-1/3"})
        self.assertEqual(result["maximum"], {"margin":"16","displacement":"1"})

    def test_pin_schema_duplicate_invalid(self):
        raw,pin = packed([(0,1)],[row(1,1,1,1)])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit(raw,pin.upper())
        for bands,rows in (([],[row(0,0,0,0)]), ([(1,0)], [row(0,0,0,0)]),
                           ([(0,1),(1,2)],[row(0,0,0,0)]), ([(0,1)],[row(0,0,0,0,0)])):
            with self.assertRaises(ValueError):
                audit(*packed(bands,rows))
        dup = b'{"support":[],"support":[],"rows":{}}'
        with self.assertRaises(ValueError):
            audit(dup, hashlib.sha256(dup).hexdigest())

    def test_seeded_enclosure_and_exact_witness_by_direct_sse(self):
        rnd=random.Random(707)
        def evaluate(spec, x):
            pairs = [(w*(b+v*x)**2, w*(a+u*x)**2) for a,u,b,v,w in spec]
            return sum(v for v,_ in pairs)-sum(v for _,v in pairs)
        for _ in range(750):
            specs = [tuple(rnd.randrange(-9,10) for _ in range(4))+(rnd.randrange(1,5),)
                     for _ in range(3)]
            bands = [(-4,rnd.randrange(-4,-1)), (rnd.randrange(0,4),4)]
            result = audit(*packed(bands,[row(*r) for r in specs]))
            values_at = {x:evaluate(specs,F(x)) for x in (-1,0,1)}
            first_curvature = values_at[1] + values_at[-1] - 2*values_at[0]
            for band_info,(left,right) in zip(result["per_band"],bands):
                low,high=map(F,band_info["margin"])
                for endpoint, key in ((low,"minimum_displacement"),(high,"maximum_displacement")):
                    x=F(band_info[key])
                    self.assertLessEqual(left,x)
                    self.assertLessEqual(x,right)
                    self.assertEqual(endpoint,evaluate(specs,x))
                # Derive the slope zero by a three-point finite difference, not coefficient expansion.
                candidates = [F(left),F(right)]
                if first_curvature:
                    stationary = (values_at[-1]-values_at[1])/(2*first_curvature)
                    if left <= stationary <= right:
                        candidates.append(stationary)
                scores=[evaluate(specs,x) for x in candidates]
                self.assertEqual((low,high),(min(scores),max(scores)))

    def test_real_cli(self):
        raw, pin = packed([(-1,1)],[row(2,0,3,1)])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"receipt.json"
            p.write_bytes(raw)
            cmd = [sys.executable, str(TOOL), str(p), "--expected-sha256"]
            ok = subprocess.run(cmd+[pin], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["margin_support"], [["0","12"]])
            bad = subprocess.run(cmd+["0"*64], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout,"")
            self.assertIn("SHA-256",bad.stderr)


if __name__ == "__main__":
    unittest.main()
