from fractions import Fraction as Q
from random import Random
import unittest

from tools.audit_paired_terminal_vi_windows import BASIS, audit


def receipt(a, b, window=(0, 2), caps=(2, 2)):
    def arm(rows, cap):
        return {"samples": [list(map(str, row)) for row in rows], "max_adjacent_gap_s": str(cap)}
    return {"time_basis": BASIS, "window_s": list(map(str, window)),
            "arm_a": arm(a, caps[0]), "arm_b": arm(b, caps[1])}


def probe(a, t):
    for (t0, v0, i0), (t1, v1, i1) in zip(a, a[1:]):
        if t0 <= t <= t1:
            x = Q(t-t0, t1-t0)
            return ((1-x)*v0+x*v1)*((1-x)*i0+x*i1)
    raise AssertionError("oracle coverage error")


def simpson(a, lo, hi):
    cuts = [lo] + [t for t, _, _ in a if lo < t < hi] + [hi]
    return sum(Q(r-l, 6) * (probe(a,l)+4*probe(a,Q(l+r,2))+probe(a,r))
               for l,r in zip(cuts,cuts[1:]))


class PairedTerminalVIWindowsTests(unittest.TestCase):
    def test_vertex_and_signed_energy(self):
        a = [(0, 0, 2), (2, 2, 0)]
        b = [(0, 0, 1), (1, 0, -1), (2, 0, 1)]
        out = audit(receipt(a,b))["complete_window_metrics"]
        self.assertEqual(out, {
            "arm_a_signed_energy_j": "4/3",
            "arm_b_signed_energy_j": "0",
            "a_minus_b_signed_energy_j": "4/3",
            "a_minus_b_mean_signed_power_w": "2/3",
            "peak_abs_power_difference_w": "1",
        })
        # The same stationary point lies in the interior of a merged subinterval.
        b = [(0, 0, 1), (2, 0, -1)]
        self.assertEqual(audit(receipt(a,b))["complete_window_metrics"], out)

    def test_match_in_energy_does_not_match_power(self):
        a = [(0, 0, 1), (2, 2, 1)]
        b = [(0, 2, 1), (2, 0, 1)]
        out = audit(receipt(a,b))["complete_window_metrics"]
        self.assertEqual(out["a_minus_b_signed_energy_j"], "0")
        self.assertEqual(out["peak_abs_power_difference_w"], "2")

    def test_coverage_original_gaps_and_no_partial_metrics(self):
        a = [(0, 1, 1), (1, 1, 1), (4, 1, 1)]
        b = [(2, 1, 1), (3, 1, 1), (4, 1, 1)]
        out = audit(receipt(a,b, (0,4), (1,1)))
        self.assertFalse(out["complete_window"])
        self.assertEqual(out["arm_a_coverage_s"], {"outside": "0", "over_gap": "3", "admitted": "1"})
        self.assertEqual(out["arm_b_coverage_s"], {"outside": "2", "over_gap": "0", "admitted": "2"})
        self.assertEqual(out["common_admitted_s"], "0")
        self.assertIsNone(out["complete_window_metrics"])
        self.assertFalse(audit(receipt(a,b, (2,3), (1,1)))["complete_window"])
        self.assertEqual(audit(receipt(a,b, (2,3), (3,1)))["common_admitted_s"], "1")

    def test_malformed_inputs_cannot_create_match(self):
        a = [(0, 0, 0), (2, 1, 1)]
        for mutate in (
            lambda r: r.update(time_basis="ASSUME"),
            lambda r: r.update(window_s=["2","2"]),
            lambda r: r["arm_b"].update(samples=[["2","0","0"],["2","1","1"]]),
            lambda r: r["arm_b"].update(max_adjacent_gap_s="0"),
            lambda r: r["arm_a"].update(samples=[[0,1,2],[3,4,5]]),
        ):
            r = receipt(a,a)
            mutate(r)
            with self.assertRaises(ValueError):
                audit(r)

    def test_random_exact_distinct_meshes(self):
        rng = Random(1972)
        for _ in range(1200):
            traces = []
            for _ in range(2):
                times = sorted({-1,7,*rng.sample(range(7), rng.randrange(1,6))})
                traces.append([(t,rng.randrange(-4,5),rng.randrange(-4,5)) for t in times])
            a,b = traces
            lo,hi = sorted(rng.sample(range(7),2))
            ea,eb = (simpson(x,lo,hi) for x in traces)
            got = audit(receipt(a,b,(lo,hi),(8,8)))["complete_window_metrics"]
            self.assertEqual((Q(got["arm_a_signed_energy_j"]), Q(got["arm_b_signed_energy_j"])), (ea,eb))
            self.assertEqual(Q(got["a_minus_b_signed_energy_j"]), ea-eb)
            self.assertEqual(Q(got["a_minus_b_mean_signed_power_w"]), (ea-eb)/(hi-lo))
            cuts = sorted({lo,hi} | {t for t,_,_ in a+b if lo < t < hi})
            peak = Q(0)
            for l,r in zip(cuts,cuts[1:]):
                mid = Q(l+r,2)
                v0,vm,v1 = [probe(a,t)-probe(b,t) for t in (l,mid,r)]
                peak = max(peak,abs(v0),abs(v1))
                curv = v0+v1-2*vm
                if curv:
                    # Coordinate is -1 at left and +1 at right.
                    x = (v0-v1)/(2*curv)
                    if -1 < x < 1:
                        peak = max(peak,abs(vm-(v1-v0)**2/(8*curv)))
            self.assertEqual(Q(got["peak_abs_power_difference_w"]), peak)


if __name__ == "__main__":
    unittest.main()
