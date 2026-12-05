from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_paired_aperture_contrast import BURDEN_MODEL, audit


def linear():
    return {"drive_samples":[[i,f"{10+i}/10"] for i in range(11)],
            "reference_samples":[[i,f"{i}/10"] for i in range(11)],
            "aperture_a_s":[2,4],"aperture_b_s":[6,8],
            "offset_s":[-1,1],"max_adjacent_gap_s":1}


def triangular():
    return {"drive_samples":[[i,2] for i in range(13)],
            "reference_samples":[[i,max(0,2-abs(i-4))] for i in range(13)],
            "aperture_a_s":[3,5],"aperture_b_s":[8,10],
            "offset_s":[-1,1],"max_adjacent_gap_s":1}


def independent_mean(rows, a, b):
    integral=F()
    for (x0,y0),(x1,y1) in zip(rows,rows[1:]):
        l,r=max(a,x0),min(b,x1)
        if l<r:
            slope=F(y1-y0,x1-x0)
            integral+=(r-l)*(y0+slope*((F(l)+r)/2-x0))
    return integral/(b-a)


class TestContrast(unittest.TestCase):
    def test_shared_translation_cancels_exactly(self):
        r=audit(linear())
        self.assertEqual(r["contrast_b_minus_a_v"],["0","0"])
        self.assertEqual(r["reference_contrast_v"],["2/5","2/5"])

    def test_interior_extremum_and_signed_orientation(self):
        p=triangular()
        r=audit(p)
        self.assertEqual(r["contrast_b_minus_a_v"],["1","3/2"])
        self.assertEqual(r["offset_witness_s"],["-1","0"])
        p["aperture_a_s"],p["aperture_b_s"]=p["aperture_b_s"],p["aperture_a_s"]
        self.assertEqual(audit(p)["contrast_b_minus_a_v"],["-3/2","-1"])

    def test_no_shrink_or_gap_bridge(self):
        p=linear()
        p["aperture_a_s"]=[0,2]
        self.assertEqual(audit(p)["status"],"HOLD")
        p=linear()
        del p["reference_samples"][5]
        self.assertEqual(audit(p)["status"],"HOLD")
        p["aperture_b_s"]=[7,8]
        p["aperture_a_s"]=[1,3]
        self.assertEqual(audit(p)["status"],"BOUNDED")

    def test_zero_width_offset_identity_and_bad_intervals(self):
        p=linear()
        p["offset_s"]=[1,1]
        self.assertEqual(audit(p)["offset_witness_s"],["1","1"])
        for k,value in [("aperture_a_s",[2,2]),("offset_s",[1,-1]),
                        ("reference_samples",[[2,0],[1,0]]),("max_adjacent_gap_s",0)]:
            v=deepcopy(p)
            v[k]=value
            with self.assertRaises(ValueError):
                audit(v)

    def test_independent_trapezoid_witnesses_and_subdivision(self):
        rng=random.Random(10412)
        for _ in range(80):
            rows=[[[i,rng.randint(-4,4)] for i in range(11)] for j in range(2)]
            p=linear()
            p["drive_samples"],p["reference_samples"]=rows
            p["aperture_a_s"]=[rng.randint(1,3),rng.randint(4,5)]
            p["aperture_b_s"]=[rng.randint(5,6),rng.randint(7,9)]
            r=audit(p)
            def actual(w):
                w=F(w)
                t=[]
                for a,b in [p["aperture_a_s"],p["aperture_b_s"]]:
                    t.append(independent_mean(rows[0],F(a),F(b))-
                             independent_mean(rows[1],a-w,b-w))
                return t[1]-t[0]
            lo,hi=map(F,r["contrast_b_minus_a_v"])
            self.assertEqual([actual(w) for w in r["offset_witness_s"]],[lo,hi])
            self.assertTrue(all(lo<=actual(F(x,16))<=hi for x in range(-16,17)))

    def test_same_shift_couples_signed_current_and_voltage(self):
        p=linear()
        p.update(drive_samples=[[i,0] for i in range(9)],
                 reference_samples=[[i,0 if i<5 else 2*i-13] for i in range(9)],
                 aperture_a_s=[2,3], aperture_b_s=[6,7],offset_s=[0,1])
        self.assertEqual(audit(p)["contrast_b_minus_a_v"],["0","2"])
        p["series_burden"]={"model":BURDEN_MODEL,"resistance_ohm":[1,2],
                           "reference_clock_current_samples_a":
                               [[i,0 if i<5 else f"{13-2*i}/2"] for i in range(9)]}
        out=audit(p)
        # Raw terminal contrast 2*offset and current contrast offset.
        # The naive independent projection is [-2,2], not sharp [0,1].
        self.assertEqual(out["contrast_b_minus_a_v"],["0","1"])
        self.assertEqual(out["offset_witness_s"],["0","1"])
        self.assertEqual(out["resistance_witness_ohm"],["1","1"])
        p["aperture_a_s"],p["aperture_b_s"]=p["aperture_b_s"],p["aperture_a_s"]
        self.assertEqual(audit(p)["contrast_b_minus_a_v"],["-1","0"])

    def test_series_burden_has_own_swept_support_and_scope(self):
        p=triangular()
        p["series_burden"]={"model":BURDEN_MODEL,"resistance_ohm":[1,2],
                           "reference_clock_current_samples_a":[[i,i] for i in range(13) if i!=4]}
        out=audit(p)
        self.assertEqual(out,{"status":"HOLD","reason":"current swept support or gap failure in A"})
        for field, value in (("model","INFERRED"),("resistance_ohm",[-1,2])):
            bad=deepcopy(p)
            bad["series_burden"][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit(bad)

    def test_independent_series_burden_witnesses_and_enclosure(self):
        rng=random.Random(6387)
        for _ in range(32):
            # Voltage knots are integral, current knots have a separate grid.
            rows=[[[i,rng.randint(-4,4)] for i in range(11)] for j in range(2)]
            current=[[F(i,2),rng.randint(-4,4)] for i in range(21)]
            p=linear()
            p["drive_samples"],p["reference_samples"]=rows
            p["series_burden"]={"model":BURDEN_MODEL,"resistance_ohm":["1/3","3/2"],
                               "reference_clock_current_samples_a":[[str(t),v] for t,v in current]}
            result=audit(p)
            lo,hi=map(F,result["contrast_b_minus_a_v"])
            def actual(w,r):
                means=[]
                for a,b in (p["aperture_a_s"],p["aperture_b_s"]):
                    means.append(independent_mean(rows[0],a,b)-
                                 independent_mean(rows[1],a-w,b-w)-
                                 r*independent_mean(current,a-w,b-w))
                return means[1]-means[0]
            self.assertEqual([actual(F(w),F(r)) for w,r in zip(result["offset_witness_s"],
                             result["resistance_witness_ohm"])],[lo,hi])
            for j in range(-16,17):
                for r in (F(1,3),F(1),F(3,2)):
                    self.assertLessEqual(lo,actual(F(j,16),r))
                    self.assertGreaterEqual(hi,actual(F(j,16),r))

    def test_disconnected_support_does_not_bridge_unadmitted_record_gap(self):
        p = linear()
        p.update(aperture_a_s=[4,5], aperture_b_s=[8,9])
        del p["reference_samples"][4:6]
        p["reference_samples"].append([11,"11/10"])
        p["offset_s"] = [-2,2]
        self.assertEqual(audit(p)["status"], "HOLD")
        del p["offset_s"]
        p["offset_regions_s"] = [[-2,-2],[2,2]]
        out = audit(p)
        self.assertEqual(out["contrast_b_minus_a_v"], ["0","0"])
        self.assertEqual(out["evaluated_offset_regions_s"], [["-2","-2"],["2","2"]])
        p["offset_regions_s"][1][0] = 1
        out = audit(p)
        self.assertEqual(out, {"status":"HOLD",
                              "reason":"reference swept support or gap failure in A for offset region 2"})

    def test_hole_extremum_is_never_used_even_with_series_burden(self):
        p = triangular()
        full = audit(p)
        del p["offset_s"]
        p["offset_regions_s"] = [[-1,"-1/2"],["1/2",1]]
        self.assertEqual(full["contrast_b_minus_a_v"], ["1","3/2"])
        out = audit(p)
        self.assertEqual(out["contrast_b_minus_a_v"], ["1","11/8"])
        self.assertEqual(out["offset_witness_s"], ["-1","-1/2"])
        p["series_burden"] = {"model": BURDEN_MODEL, "resistance_ohm": [1,2],
                                "reference_clock_current_samples_a": [[i,i] for i in range(13)]}
        out = audit(p)
        self.assertEqual(out["contrast_b_minus_a_v"], ["-9","-29/8"])
        self.assertEqual(out["offset_witness_s"], ["-1","-1/2"])
        self.assertEqual(out["resistance_witness_ohm"], ["2","1"])

    def test_bad_region_lists_and_conflicting_fields_are_not_silently_repaired(self):
        p = linear()
        p["offset_regions_s"] = [[0,0]]
        with self.assertRaises(ValueError):
            audit(p)
        del p["offset_s"]
        for regions in ([], [[1,1],[0,0]], [[-1,0],[0,1]], [[-1,1],[0,1]],
                        [[1,-1]], [[k,k] for k in range(129)]):
            with self.subTest(regions=regions), self.assertRaises(ValueError):
                audit({**p, "offset_regions_s": regions})

    def test_separate_caps_admit_slow_channel_without_bridging_fast_channel(self):
        p = linear()
        p.update(drive_samples=[[i,0] for i in range(0,13,2)],
                 reference_samples=[[i,i] for i in range(0,13,2)],
                 aperture_a_s=[2,4], aperture_b_s=[6,8], offset_s=[0,0])
        p["series_burden"] = {"model": BURDEN_MODEL, "resistance_ohm": [1,1],
                               "reference_clock_current_samples_a": [[i,i] for i in range(13)]}
        self.assertEqual(audit(p)["reason"], "drive support or gap failure in A")
        p["max_adjacent_gap_s"] = 2
        expected = audit(p)
        self.assertEqual(expected["contrast_b_minus_a_v"], ["-8","-8"])
        del p["max_adjacent_gap_s"]
        p["max_adjacent_gaps_s"] = {"drive":2,"reference":2,"current":1}
        got = audit(p)
        self.assertEqual(got.pop("evaluated_max_adjacent_gaps_s"),
                         {"drive":"2","reference":"2","current":"1"})
        self.assertEqual(got, expected)
        del p["series_burden"]["reference_clock_current_samples_a"][3]
        self.assertEqual(audit(p), {"status":"HOLD","reason":
                                     "current swept support or gap failure in A"})
        del p["max_adjacent_gaps_s"]
        p["max_adjacent_gap_s"] = 2
        self.assertEqual(audit(p)["status"], "BOUNDED")

    def test_gap_cap_schema_is_exclusive_and_requires_exact_active_roles(self):
        p = linear()
        p["max_adjacent_gaps_s"] = {"drive":1,"reference":1}
        with self.assertRaises(ValueError):
            audit(p)
        del p["max_adjacent_gap_s"]
        del p["offset_s"]
        p["offset_regions_s"] = [[-1,-1],[1,1]]
        self.assertEqual(audit(p)["contrast_b_minus_a_v"], ["0","0"])
        for caps in ({"drive":1},{"drive":1,"reference":1,"current":1},
                     {"drive":1,"reference":0},{"drive":True,"reference":1}):
            with self.subTest(caps=caps), self.assertRaises(ValueError):
                audit({**p,"max_adjacent_gaps_s":caps})

    def test_live_cli_byte_pin(self):
        tool=Path(__file__).resolve().parents[1]/"tools/audit_wgfmu_paired_aperture_contrast.py"
        raw=json.dumps(triangular()).encode()
        with TemporaryDirectory() as directory:
            path=Path(directory)/"trace.json"
            path.write_bytes(raw)
            cmd=[sys.executable,str(tool),str(path),"--expected-sha256",sha256(raw).hexdigest()]
            run=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            path.write_bytes(raw+b" ")
            run=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(run.returncode,2)
            self.assertEqual(json.loads(run.stdout)["status"],"HOLD")
