import hashlib
from fractions import Fraction
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_trace_phase_decimation import audit


def trace(v, i):
    return ("time_s,voltage_v,current_a\n" +
            "".join(f"{k},{x},{y}\n" for k, (x, y) in enumerate(zip(v, i)))).encode()


class TracePhaseDecimation(unittest.TestCase):
    def test_reversal_and_phase_peak_loss(self):
        result = audit(trace([0, 1, 2, 1, 0], [0, 2, 8, 4, 0]), [2])
        self.assertEqual(result["full"], {"recorded_rows": 5, "area_A_V": "-2", "peak_A": "8",
                                         "absolute_trapezoid_terms_A_V": "14"})
        report = result["factors"][0]
        self.assertEqual([x["retained"] for x in report["phases"]], [3, 4])
        self.assertEqual([x["area_A_V"] for x in report["phases"]], ["0", "-1"])
        self.assertEqual(report["peak_fraction_range"], {"min": "1/2", "max": "1"})
        self.assertEqual(report["normalized_absolute_area_error_range"], {"min": "1/14", "max": "1/7"})

    def test_all_phases_against_independent_mask_and_affine_integral(self):
        volts = [3, 5, 1, -4, -3, 4, 1, 5, 2]
        currents = [2*x+1 for x in volts]
        result = audit(trace(volts, currents), [4, 2, 3])
        self.assertEqual([f["factor"] for f in result["factors"]], [2, 3, 4])
        # Primitive V²+V for all record-defined pieces when I=2V+1.
        expected_area = (volts[-1]**2 + volts[-1]) - (volts[0]**2 + volts[0])
        for f in result["factors"]:
            for j, row in enumerate(f["phases"]):
                ix = {0, len(volts)-1} | {k for k in range(len(volts)) if k % f["factor"] == j}
                self.assertEqual(row["retained"], len(ix))
                self.assertEqual(Fraction(row["area_A_V"]), expected_area)
                self.assertEqual(Fraction(row["peak_A"]), max(abs(currents[k]) for k in ix))
                self.assertEqual(row["area_minus_full_A_V"], "0")

    def test_zero_denominators_do_not_invent_retention_or_normalized_error(self):
        result = audit(trace([0, 1, 1, 2], [0, 0, 0, 0]), [2])["factors"][0]
        self.assertIsNone(result["peak_fraction_range"])
        self.assertIsNone(result["normalized_absolute_area_error_range"])

    def test_gap_cap_withholds_only_unsupported_path_scores(self):
        raw = trace(list(range(7)), [0, 1, 10, 3, 4, 5, 6]).replace(b"6,6,6", b"8,6,6")
        out = audit(raw, [2], max_observed_gap_s="3")
        self.assertEqual(out["full"]["largest_observed_gap_s"], "3")
        self.assertEqual(out["full"]["integral_support"], "QUALIFIED")
        f = out["factors"][0]
        self.assertEqual((f["integral_qualified_phases"], f["total_phases"]), (1, 2))
        no, yes = f["phases"]
        self.assertEqual((no["largest_retained_gap_s"], no["integral_support"]), ("4", "HELD_THINNED_GAP"))
        self.assertIsNone(no["area_A_V"])
        self.assertIsNone(no["area_minus_full_A_V"])
        self.assertEqual(no["peak_A"], "10")
        self.assertEqual((yes["largest_retained_gap_s"], yes["integral_support"]), ("3", "QUALIFIED"))
        self.assertEqual(f["area_minus_full_A_V_range"],
                         dict.fromkeys(("min", "max"), yes["area_minus_full_A_V"]))
        held = audit(raw, [2], max_observed_gap_s="2")
        self.assertIsNone(held["full"]["area_A_V"])
        self.assertIsNone(held["factors"][0]["area_minus_full_A_V_range"])
        self.assertEqual(held["factors"][0]["total_phases"], 2)
        self.assertEqual(held["factors"][0]["peak_fraction_range"], f["peak_fraction_range"])
        for bad in (False, "0", "-1", "nan"):
            with self.assertRaisesRegex(ValueError, "positive exact decimal"):
                audit(raw, [2], max_observed_gap_s=bad)

    def test_short_spans_can_still_skip_recorded_voltage_turn(self):
        raw = trace([0, 1, 2, 1, 0], [0, 2, 8, 4, 0])
        cap_only = audit(raw, [2], max_observed_gap_s="2")
        self.assertEqual(cap_only["factors"][0]["integral_qualified_phases"], 2)
        out = audit(raw, [2], max_observed_gap_s="2", require_recorded_voltage_turns=True)
        self.assertEqual(out["full"]["recorded_voltage_turn_runs"], 1)
        f = out["factors"][0]
        self.assertEqual((f["integral_qualified_phases"], f["total_phases"]), (1, 2))
        kept, held = f["phases"]
        self.assertEqual(kept["integral_support"], "QUALIFIED")
        self.assertEqual(held["integral_support"], "HELD_MISSING_RECORDED_VOLTAGE_TURN")
        self.assertEqual(held["missed_recorded_voltage_turns"], 1)
        self.assertIsNone(held["area_minus_full_A_V"])
        self.assertEqual(held["peak_A"], "4")
        self.assertEqual(f["peak_fraction_range"], cap_only["factors"][0]["peak_fraction_range"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            audit(raw, [2], require_recorded_voltage_turns=1)

    def test_turn_support_matches_exhaustive_recorded_run_oracle(self):
        # A turn is an interior constant run flanked by values on the same side.
        # Brute-force spans and explicit retained-set intersection avoid shared logic.
        for volts in itertools.product(range(3), repeat=5):
            turns = []
            for lo in range(1, 4):
                for hi in range(lo, 4):
                    level = volts[lo]
                    if set(volts[lo:hi+1]) == {level} and (
                            (volts[lo-1]-level) * (volts[hi+1]-level) > 0):
                        turns.append(set(range(lo, hi+1)))
            out = audit(trace(volts, [1, 2, 3, 4, 5]), [2, 3],
                        require_recorded_voltage_turns=True)
            self.assertEqual(out["full"]["recorded_voltage_turn_runs"], len(turns))
            for f in out["factors"]:
                for phase in f["phases"]:
                    retained = {0, 4} | {i for i in range(1, 4) if i % f["factor"] == phase["phase"]}
                    missed = sum(not (turn & retained) for turn in turns)
                    self.assertEqual(phase["missed_recorded_voltage_turns"], missed)
                    self.assertEqual(phase["area_A_V"] is None, missed > 0)

    def test_bad_schema_numbers_order_and_factor(self):
        valid = trace([0, 1, 2, 1, 0], [0, 2, -8, 4, 0])
        for raw in (valid.replace(b"time_s", b"time"), valid.replace(b"-8", b"nan"),
                    valid.replace(b"2,2,-8", b"1,2,-8"), valid + b"5,0\n"):
            with self.assertRaises(ValueError):
                audit(raw, [2])
        for f in ([4], [True], [2, 2], [3.0], []):
            with self.assertRaises(ValueError):
                audit(valid, f)

    def test_cli_two_external_pins_and_plan_trace_binding(self):
        with tempfile.TemporaryDirectory() as d:
            raw = trace([0, 1, 2, 1, 0], [0, 2, 8, 4, 0])
            tr, plan = Path(d)/"trace.csv", Path(d)/"plan.json"
            tr.write_bytes(raw)
            tr_pin = hashlib.sha256(raw).hexdigest()

            def run(ref, mutate=False, **policy):
                contents = json.dumps({"factors": [2, 3], "trace_sha256": ref, **policy}).encode()
                plan.write_bytes(contents + (b" " if mutate else b""))
                return subprocess.run([sys.executable, "-m", "tools.audit_trace_phase_decimation",
                    str(tr), str(plan), "--expected-trace-sha256", tr_pin,
                    "--expected-plan-sha256", hashlib.sha256(contents).hexdigest()],
                    capture_output=True, text=True)

            ok = run(tr_pin)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["trace_sha256"], tr_pin)
            turns = run(tr_pin, require_recorded_voltage_turns=True)
            self.assertEqual(turns.returncode, 0, turns.stderr)
            self.assertEqual(json.loads(turns.stdout)["full"]["recorded_voltage_turn_runs"], 1)
            for bad in (run("0" * 64), run(tr_pin, mutate=True),
                        run(tr_pin, require_recorded_voltage_turns=None)):
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, "")
            tr.write_bytes(raw + b" ")
            self.assertEqual(run(tr_pin).returncode, 2)


if __name__ == "__main__":
    unittest.main()
