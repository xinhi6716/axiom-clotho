from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_slew_bounded_plateau import BASIS, audit, policy_sha256
from tools.audit_wgfmu_attained_plateau import audit as audit_pwl


def setup(k="400", rows=None, window=(0, "0.0001"), gap="0.0001"):
    return {
        "time_basis": BASIS, "window_s": list(window), "target_v": ["0.49", "0.51"],
        "slew_policy": {"max_slew_v_per_s": k, "max_adjacent_gap_s": gap,
                        "calibration_sha256": "a" * 64},
        "samples": rows if rows is not None else [
            {"t_s": 0, "dut_voltage_v": ["0.5", "0.5"]},
            {"t_s": "0.0001", "dut_voltage_v": ["0.5", "0.5"]}],
    }


def evaluate(receipt):
    return audit(receipt, expected_policy_sha256=policy_sha256(receipt["slew_policy"]))


def samples(vals):
    return [{"t_s": i, "dut_voltage_v": list(band)} for i, band in enumerate(vals)]


def direct_oracle(vals, k, start, end):
    # Direct all-cones oracle: enumerate all pairwise line intersections of
    # all active cone branches between consecutive sample knots.
    lower = lambda t: max(a-k*abs(t-i) for i, (a,b) in enumerate(vals))
    upper = lambda t: min(b+k*abs(t-i) for i, (a,b) in enumerate(vals))
    if any(lower(i) > upper(i) for i in range(len(vals))):
        return None
    knots = sorted({start, end} | {i for i in range(len(vals)) if start < i < end})
    cuts = set(knots)
    for l, r in zip(knots, knots[1:]):
        for idx, sgn in ((0, -1), (1, 1)):
            vals_l = [a[idx]+sgn*k*abs(l-i) for i,a in enumerate(vals)]
            vals_r = [a[idx]+sgn*k*abs(r-i) for i,a in enumerate(vals)]
            for i, j in combinations(range(len(vals)), 2):
                dl, dr = vals_l[i]-vals_l[j], vals_r[i]-vals_r[j]
                if dl * dr < 0:
                    cuts.add(l + (r-l)*Fraction(dl)/(dl-dr))
    return [str(min(map(lower, cuts))), str(max(map(upper, cuts)))]


class SlewPlateauTest(unittest.TestCase):
    def test_chord_is_not_guarantee(self):
        r = setup()
        prior = audit_pwl({"target_v": r["target_v"], "samples": r["samples"],
                           "max_adjacent_gap_s": r["slew_policy"]["max_adjacent_gap_s"]})
        self.assertEqual(prior["status"], "QUALIFIED")
        result = evaluate(r)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["reason"], "FEASIBLE_EXCURSION_OUTSIDE_TARGET")
        self.assertEqual(result["full_span_voltage_bounds_v"], ["12/25", "13/25"])
        self.assertEqual(evaluate(setup("100"))["full_span_voltage_bounds_v"],
                         ["99/200", "101/200"])
        self.assertEqual(evaluate(setup("100"))["status"], "QUALIFIED")
        self.assertEqual(evaluate(setup("200"))["status"], "QUALIFIED")  # closed band, equality

    def test_original_gaps_and_unbracketed(self):
        self.assertEqual(evaluate(setup(window=("0.00001","0.000015"),
                                        gap="0.00002"))["reason"], "ORIGINAL_GAP_EXCEEDS_CAP")
        self.assertEqual(evaluate(setup(window=(0,"0.00011")))["reason"], "WINDOW_NOT_BRACKETED")

    def test_clipped_aperture_is_not_full_segment(self):
        result = evaluate(setup(window=(0, "0.00002")))
        self.assertEqual(result["status"], "QUALIFIED")
        self.assertEqual(result["full_span_voltage_bounds_v"], ["123/250", "127/250"])

    def test_global_infeasible_with_each_neighbor_pair_feasible(self):
        r = setup(1, samples([(0,0),(0,10),(3,3)]), (0,2), 1)
        result = evaluate(r)
        self.assertEqual(result["reason"], "SAMPLES_CONTRADICT_SLEW_CAP")
        self.assertIsNone(result["full_span_voltage_bounds_v"])

    def test_distant_knot_tightens_earlier_interval(self):
        r = setup(1, samples([(0,5),(0,5),(0,0)]), (0,1), 1)
        self.assertEqual(evaluate(r)["full_span_voltage_bounds_v"], ["-1/2", "2"])

    def test_constant_degenerate_and_strict_input(self):
        r = setup(0, samples([("0.49","0.51"),("0.5","0.51"),("0.48","0.5")]), (0,2), 1)
        self.assertEqual(evaluate(r)["full_span_voltage_bounds_v"], ["1/2", "1/2"])
        for bad in (None, True, 0.5, "nan", "0.5 V", ["0.5"]):
            with self.subTest(bad=bad):
                r = setup()
                r["samples"][0]["dut_voltage_v"] = [bad, "0.5"]
                with self.assertRaises(ValueError):
                    evaluate(r)
        for field, val in (("time_basis", "nominal"), ("window_s", [0,0]), ("target_v",[2,1])):
            r = setup()
            r[field] = val
            with self.assertRaises(ValueError):
                evaluate(r)
        r = setup()
        r["samples"][1]["t_s"] = 0
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            evaluate(r)
        r = setup()
        r["slew_policy"]["calibration_sha256"] = None
        with self.assertRaisesRegex(ValueError, "external calibration"):
            evaluate(r)

    def test_against_direct_fraction_oracle(self):
        rng = random.Random(482)
        for _ in range(500):
            n = rng.randrange(2, 8)
            vals = [sorted(rng.choices(range(-4,5), k=2)) for _ in range(n)]
            k = rng.randrange(0, 5)
            l, r = sorted(rng.sample(range(0, 4*(n-1)+1), 2))
            start, end = Fraction(l,4), Fraction(r,4)
            expect = direct_oracle(vals, k, start, end)
            obs = evaluate(setup(k, samples(vals), (str(start),str(end)), 1))
            self.assertEqual(obs["full_span_voltage_bounds_v"], expect, (k,vals,start,end))
            if expect is None:
                self.assertEqual(obs["reason"], "SAMPLES_CONTRADICT_SLEW_CAP")

    def test_cli_pins_policy_and_bytes_and_rejects_duplicate_json(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_slew_bounded_plateau.py"
        with TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"

            def run(raw, *, policy_id=None, digest=None):
                p.write_bytes(raw)
                return subprocess.run([sys.executable, str(script), str(p),
                                       "--expected-sha256", digest or sha256(raw).hexdigest(),
                                       "--expected-policy-sha256", policy_id or good_policy],
                                      capture_output=True, check=False, text=True)

            r = setup("100")
            good_policy = policy_sha256(r["slew_policy"])
            raw = json.dumps(r).encode()
            self.assertEqual(run(raw).returncode, 0)
            self.assertEqual(json.loads(run(raw).stdout)["status"], "QUALIFIED")
            self.assertIn("pinned", run(raw, policy_id="0"*64).stdout)
            self.assertIn("mismatch", run(raw, digest="0"*64).stdout)
            self.assertIn("duplicate", run(b'{"target_v": [],'+raw[1:]).stdout)
            r["slew_policy"]["max_slew_v_per_s"] = "400"
            bad = run(json.dumps(r).encode(), policy_id=policy_sha256(r["slew_policy"]))
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(json.loads(bad.stdout)["reason"], "FEASIBLE_EXCURSION_OUTSIDE_TARGET")
