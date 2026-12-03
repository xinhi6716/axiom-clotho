from fractions import Fraction as F
import io
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.audit_paired_current_dwell import BASIS
from tools.audit_paired_current_slope_envelope import audit, main, policy_sha256


def receipt(a, b, caps=("1", "1"), window=("0", "2"), gap="2"):
    return {"time_basis": BASIS, "window_s": list(window),
            "arm_a": {"samples": a, "max_adjacent_gap_s": gap},
            "arm_b": {"samples": b, "max_adjacent_gap_s": gap},
            "slope_caps_a_per_s": list(caps)}


def proof(r):
    return audit(r, expected_policy_sha256=policy_sha256(r["slope_caps_a_per_s"]))


def slow_cones(samples, cap):
    """Independent global cone arrangement: sample all breaks and line intersections."""
    points = [tuple(map(F, pair)) for pair in samples]
    lower = upper = F(0)
    for (t0, _), (t1, _) in zip(points, points[1:]):
        roofs, floors = [], []
        for t, y in points:
            m = cap if t <= t0 else -cap
            roofs.append((m, y-m*t))
            floors.append((-m, y+m*t))
        for lines, select in ((roofs, min), (floors, max)):
            cuts = {t0, t1}
            for m, a in lines:
                for n, b in lines:
                    if m != n:
                        x = (b-a)/(m-n)
                        if t0 < x < t1:
                            cuts.add(x)
            def val(x):
                return select(m*x+b for m,b in lines)
            amount = sum((v-u)*(val(u)+val(v))/2
                         for u,v in zip(sorted(cuts), sorted(cuts)[1:]))
            if select is min:
                upper += amount
            else:
                lower += amount
    return lower,upper


class PairedSlopeEnvelopeTests(unittest.TestCase):
    def test_equal_chords_do_not_certify_equal_analog_charge(self):
        got = proof(receipt([[0,0],[2,0]], [[0,0],[2,0]]))
        self.assertEqual(got["arms"]["arm_a"]["signed_charge_bounds_c"], ["-1","1"])
        self.assertEqual(got["b_minus_a_signed_charge_bounds_c"], ["-2","2"])
        self.assertEqual(got["ordering"],"EITHER_STRICT_ORDER")
        got = proof(receipt([[0,0],[2,2]], [[0,1],[2,3]]))
        self.assertEqual(got["b_minus_a_signed_charge_bounds_c"], ["2","2"])
        self.assertEqual(got["ordering"],"B_ALWAYS_HIGHER")
        got = proof(receipt([[0,0],[2,0]], [[0,-1],[2,-1]], caps=("0","0")))
        self.assertEqual(got["b_minus_a_signed_charge_bounds_c"], ["-2","-2"])
        self.assertEqual(got["ordering"],"A_ALWAYS_HIGHER")

    def test_original_gap_anchors_and_violations_hold(self):
        for fixture, status in (
            (receipt([[-1,0],[2,0]], [[0,0],[2,0]], gap="3"), "HOLD_MISSING_EXACT_WINDOW_ANCHOR"),
            (receipt([[0,0],[2,0]], [[0,0],[1,0],[2,0]], gap="1"), "HOLD_ORIGINAL_ADJACENCY_GAP"),
            (receipt([[0,0],[2,3]], [[0,0],[2,0]]), "HOLD_ANCHORS_CONTRADICT_SLOPE_CAP"),
            (receipt([[0,0],[1,1],[2,0]], [[0,0],[2,0]], caps=("0","1")),
             "HOLD_ANCHORS_CONTRADICT_SLOPE_CAP"),
        ):
            got = proof(fixture)
            self.assertEqual(got["status"], "HOLD")
            self.assertEqual(got["arms"]["arm_a"]["status"],status)
            self.assertIsNone(got["b_minus_a_signed_charge_bounds_c"])

    def test_asynchronous_exact_global_cones(self):
        rng = random.Random(44713)
        for _ in range(700):
            cap_a, cap_b = [F(rng.randint(0,6),3) for _ in range(2)]
            traces=[]
            for cap in (cap_a,cap_b):
                ts=[F(0)]+sorted({F(rng.randrange(1,16),8) for _ in range(5)})+[F(2)]
                acc=F(rng.randint(-8,8),7)
                samples=[[str(ts[0]),str(acc)]]
                for t,u in zip(ts,ts[1:]):
                    acc += (u-t)*cap*rng.randint(-8,8)/8
                    samples.append([str(u),str(acc)])
                traces.append(samples)
            a,b=traces
            al,ah=slow_cones(a,cap_a);bl,bh=slow_cones(b,cap_b)
            got=proof(receipt(a,b,caps=list(map(str,(cap_a,cap_b)))))
            self.assertEqual(got["arms"]["arm_a"]["signed_charge_bounds_c"],list(map(str,(al,ah))))
            self.assertEqual(got["arms"]["arm_b"]["signed_charge_bounds_c"],list(map(str,(bl,bh))))
            self.assertEqual(got["b_minus_a_signed_charge_bounds_c"],list(map(str,(bl-ah,bh-al))))

    def test_cli_and_pin(self):
        r=receipt([[0,0],[2,0]],[[0,0],[2,0]])
        digest=policy_sha256(["1.0","1/1"])
        for obj, pin, status in ((r,digest,0),(r,"0"*64,2),
                                 ({**r,"window_s":["1","2"]},digest,1)):
            with patch("sys.stdin",SimpleNamespace(buffer=io.BytesIO(json.dumps(obj).encode()))), \
                 patch("sys.stdout",io.StringIO()) as out, patch("sys.stderr",io.StringIO()) as err:
                self.assertEqual(main(["--expected-policy-sha256",pin]),status)
                if status==2:
                    self.assertIn("external SHA-256",err.getvalue())
                else:
                    self.assertEqual(json.loads(out.getvalue())["status"],"HOLD" if status else "BOUNDED")
        for bad in (["-1","1"],[True,"1"],[0.125,"1"]):
            with self.assertRaises(ValueError):
                policy_sha256(bad)


if __name__ == "__main__":
    unittest.main()
