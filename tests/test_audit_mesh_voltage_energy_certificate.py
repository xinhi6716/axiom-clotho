from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools import audit_mesh_voltage_energy_certificate as mesh

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_mesh_voltage_energy_certificate.py"


def arm(v, i=((0,0),(3,0)), gap=3):
    def trace(data):
        return {"samples":[list(x) for x in data], "max_adjacent_gap_s":gap}
    return dict(current=trace(i),voltage=trace(v))


def receipt(v, depth, *, i=((0,0),(3,0)), gap=3, caps=(1,1)):
    return dict(time_basis=mesh.dwell.BASIS,window_s=[0,3],mesh_depth=depth,
                slope_caps_a_per_s=list(caps),arm_a=arm(((0,0),(3,0))),
                arm_b=arm(v,i,gap))


def audit(r):
    return mesh.audit(r,expected_policy_sha256=mesh.policy_sha256(
        r["slope_caps_a_per_s"],r["mesh_depth"]))


class TestMeshCertificate(unittest.TestCase):
    def test_sharp_affine_prior_is_not_manufactured_mesh_attainment(self):
        v=[(0,-1),(3,2)]
        lo=audit(receipt(v,0))
        hi=audit(receipt(v,1))
        self.assertEqual(lo["b_minus_a_attainable_interval_j"],["0","0"])
        self.assertTrue(lo["arms"]["arm_b"]["intersected_sharp_affine_prior"])
        self.assertEqual(lo["b_minus_a_outer_interval_j"],hi["b_minus_a_outer_interval_j"])
        self.assertNotEqual(lo["b_minus_a_attainable_interval_j"],hi["b_minus_a_attainable_interval_j"])

    def test_nested_certificates_and_shrinking_error_on_non_affine_mixed(self):
        v=[(0,-2),(1,1),(3,-1)]
        all_d=[audit(receipt(v,d)) for d in range(6)]
        for older,newer in zip(all_d,all_d[1:]):
            ol,il=map(Q,older["b_minus_a_minimum_bracket_j"])
            nl,jl=map(Q,newer["b_minus_a_minimum_bracket_j"])
            ih,oh=map(Q,older["b_minus_a_maximum_bracket_j"])
            jh,nh=map(Q,newer["b_minus_a_maximum_bracket_j"])
            self.assertTrue(ol<=nl<=jl<=il<=ih<=jh<=nh<=oh)
            self.assertLess(Q(newer["arms"]["arm_b"]["mesh_discretization_error_bound_j"]),
                            Q(older["arms"]["arm_b"]["mesh_discretization_error_bound_j"]))
            self.assertFalse(newer["arms"]["arm_b"]["intersected_sharp_affine_prior"])

    def test_saturated_anchors_force_energy_on_arbitrary_pwl(self):
        v=[(0,-2),(1,1),(3,-1)]
        x=audit(receipt(v,0,i=((0,0),(3,3))))
        self.assertEqual(x["b_minus_a_attainable_interval_j"],x["b_minus_a_outer_interval_j"])
        self.assertEqual(x["arms"]["arm_b"]["mesh_discretization_error_bound_j"],"0")

    def test_original_adjacency_not_replaced_by_mesh(self):
        v=[(0,-2),(1,1),(2,-1),(3,1)]
        x=audit(receipt(v,5,gap=1))
        self.assertEqual(x["arms"]["arm_b"]["status"],"HOLD_ORIGINAL_CURRENT_GAP")
        self.assertIsNone(x["b_minus_a_outer_interval_j"])

    def test_cli_depth_is_pinned(self):
        r=receipt([(0,-2),(1,1),(3,-1)],2)
        pin=mesh.policy_sha256(r["slope_caps_a_per_s"],2)
        args=[sys.executable,str(FILE),"--expected-policy-sha256",pin]
        p=subprocess.run(args,input=json.dumps(r),text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout),audit(r))
        r["mesh_depth"]=3
        p=subprocess.run(args,input=json.dumps(r),text=True,capture_output=True)
        self.assertEqual(p.returncode,2)
        self.assertIn("SHA-256",p.stderr)

    def test_independent_box_slice_vertex_enumeration(self):
        # Optimize explicitly over every vertex of the slope box sliced
        # by the endpoint equality: all but one slope are at their cap.
        rng=random.Random(91)
        for _ in range(300):
            h=[rng.randint(1,4) for _ in range(rng.randint(2,5))]
            width=sum(h)
            knots=[Q(sum(h[:j])) for j in range(len(h)+1)]
            vs=[Q(rng.randint(-6,6)) for _ in knots]
            x=Q(rng.randint(-5,5))
            y=x+Q(rng.randint(-width*2,width*2),2)
            scores=[]
            for free, w in enumerate(h):
                for signs in product((-1,1),repeat=len(h)-1):
                    slopes=[*signs[:free],None,*signs[free:]]
                    a= (y-x-sum(a*b for a,b in zip(h,slopes) if b is not None))/w
                    if abs(a)>1:
                        continue
                    slopes[free]=a
                    current=x
                    score=Q()
                    for dt,u,v,k in zip(h,vs,vs[1:],slopes):
                        m=(v-u)/dt
                        score+=dt*u*current+dt*dt*(m*current+u*k)/2+dt**3*m*k/3
                        current+=dt*k
                    self.assertEqual(current,y)
                    scores.append(score)
            lo,hi,_=mesh._interval(knots,vs,x,y,Q(1),0)
            self.assertEqual((lo,hi),(min(scores),max(scores)))


if __name__ == "__main__":
    unittest.main()
