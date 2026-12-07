from fractions import Fraction as F
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_trace_phase_decimation import audit

SUM = "absolute_chord_polarity_charge_error_sum_C"
MAX = "absolute_chord_polarity_charge_error_max_C"
WORST = "absolute_chord_polarity_charge_worst_chord"


def csv_trace(times, currents):
    return ("time_s,voltage_v,current_a\n" + "".join(
        f"{t},.3,{i}\n" for t, i in zip(times, currents, strict=True))).encode()


def oracle_chord(t0, t1, i0, i1):
    knots = [(F(t0), F(i0)), (F(t1), F(i1))]
    if i0*i1 < 0:
        knots.insert(1, ((F(t0)*i1 - F(t1)*i0)/(i1-i0), F(0)))
    qpos = qneg = F(0)
    for (lo, x), (hi, y) in zip(knots, knots[1:]):
        q = (hi-lo)*(x+y)/2
        if q > 0:
            qpos += q
        else:
            qneg -= q
    return qpos, qneg


class TracePhaseChargePolarity(unittest.TestCase):
    def test_temporal_redistribution_hidden_by_all_global_polarities(self):
        raw = csv_trace(range(5), [2, 3, 2, 1, 2])
        plain = audit(raw, [2], report_time_charge=True)
        self.assertNotIn(SUM, plain["factors"][0]["phases"][0])
        rich = audit(raw, [2], report_time_charge=True,
                     report_local_time_charge_distortion=True)
        first = rich["factors"][0]["phases"][0]
        self.assertEqual(first["area_A_V"], "0")
        self.assertEqual(first["piecewise_linear_time_charge_minus_full_C"],
                         {"positive": "0", "negative": "0", "net": "0"})
        self.assertEqual(first[SUM], "2")
        self.assertEqual(first[MAX], "1")
        self.assertEqual(first[WORST], {
            "chord_ordinals": [1, 3],
            "retained_polarity_charge_C": {"positive": "4", "negative": "0"},
            "recorded_polarity_charge_C": {"positive": "5", "negative": "0"},
        })

    def test_qualified_zeros_vs_thinned_and_source_gaps(self):
        raw = csv_trace(range(5), [2, 2, 2, 2, 2])
        good = audit(raw, [2], max_observed_gap_s="2",
                     report_local_time_charge_distortion=True)["factors"][0]
        self.assertEqual(good[SUM + "_range"], {"min": "0", "max": "0"})
        self.assertIsNone(good["phases"][0][WORST])
        for cap, status in ((".5", "HELD_SOURCE_GAP"), ("1", "HELD_THINNED_GAP")):
            result = audit(raw, [2], max_observed_gap_s=cap,
                           report_local_time_charge_distortion=True)["factors"][0]
            self.assertIsNone(result[SUM + "_range"])
            self.assertIsNone(result[MAX + "_range"])
            for phase in result["phases"]:
                self.assertEqual(phase["integral_support"], status)
                self.assertEqual(phase["peak_A"], "2")
                self.assertTrue(all(phase[k] is None for k in (SUM, MAX, WORST)))
        raw = csv_trace(range(5), [0, 2, 0, 0, 0])
        mixed = audit(raw, [2], max_omitted_current_residual_a="1.5",
                      report_local_time_charge_distortion=True)["factors"][0]
        first, second = mixed["phases"]
        self.assertEqual(first["integral_support"], "HELD_THINNED_CURRENT_RESIDUAL")
        self.assertIsNone(first[SUM])
        self.assertEqual(second["integral_support"], "QUALIFIED")

    def test_independent_zero_knot_oracle_and_earliest_tie(self):
        t = [0, 1, 3, 4, 7]
        sign_values = (-2, 0, 3)
        for vals in itertools.product(sign_values, repeat=5):
            raw = csv_trace(t, vals)
            factors = audit(raw, [2, 3], report_local_time_charge_distortion=True)["factors"]
            for report in factors:
                k = report["factor"]
                for p in report["phases"]:
                    points = [0] + [i for i in range(1, 4) if i % k == p["phase"]] + [4]
                    expected = []
                    for lo, hi in zip(points, points[1:]):
                        thin = oracle_chord(t[lo], t[hi], vals[lo], vals[hi])
                        pieces = [oracle_chord(t[j], t[j+1], vals[j], vals[j+1]) for j in range(lo, hi)]
                        full = tuple(map(sum, zip(*pieces)))
                        error = sum(abs(a-b) for a,b in zip(thin, full))
                        expected.append((error, (lo+1, hi+1), thin, full))
                    largest, witness, thin, full = max(expected, key=lambda r: r[0])
                    self.assertEqual(F(p[SUM]), sum(e[0] for e in expected))
                    self.assertEqual(F(p[MAX]), largest)
                    if largest:
                        self.assertEqual(p[WORST]["chord_ordinals"], list(witness))
                        for actual, values in (("retained", thin), ("recorded", full)):
                            pair = p[WORST][actual + "_polarity_charge_C"]
                            self.assertEqual(tuple(F(pair[k]) for k in ("positive", "negative")), values)
                    else:
                        self.assertIsNone(p[WORST])

    def test_frozen_cli_plan_pin_and_boolean(self):
        raw = csv_trace(range(5), [2, 3, 2, 1, 2])
        tool = Path(__file__).resolve().parents[1] / "tools/audit_trace_phase_decimation.py"
        digest = lambda b: sha256(b).hexdigest()
        with TemporaryDirectory() as tmp:
            trace, plan = (Path(tmp) / name for name in ("trace.csv", "plan.json"))
            trace.write_bytes(raw)
            args = [sys.executable, str(tool), str(trace), str(plan),
                    "--expected-trace-sha256", digest(raw), "--expected-plan-sha256"]
            def encoded(policy):
                return json.dumps({"trace_sha256": digest(raw), "factors": [2],
                                   "report_local_time_charge_distortion": policy}).encode()
            plan.write_bytes(encoded(True))
            got = subprocess.run(args + [digest(encoded(True))], capture_output=True, check=True)
            self.assertEqual(json.loads(got.stdout)["factors"][0]["phases"][0][SUM], "2")
            for value in (1, None, False):
                plan.write_bytes(encoded(value))
                pin = digest(encoded(value)) if value is not False else digest(encoded(True))
                got = subprocess.run(args + [pin], capture_output=True)
                self.assertEqual((got.returncode, got.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
