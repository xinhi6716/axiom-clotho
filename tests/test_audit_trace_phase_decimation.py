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


def trace(v, i, *, times=None):
    return ("time_s,voltage_v,current_a\n" +
            "".join(f"{t},{x},{y}\n" for t, x, y in
                    zip(range(len(v)) if times is None else times, v, i))).encode()


class TracePhaseDecimation(unittest.TestCase):
    def test_flat_voltage_hides_time_charge_error(self):
        raw = trace([1]*5, [1, -1, 1, -1, 1], times=[0, 1, 3, 4, 8])
        opts = dict(report_piecewise_linear_absolute_area=True)
        legacy = audit(raw, [2], **opts)
        self.assertEqual(legacy, audit(raw, [2], report_time_charge=False, **opts))
        out = audit(raw, [2], report_time_charge=True, **opts)
        key = "piecewise_linear_time_charge_C"
        delta = "piecewise_linear_time_charge_minus_full_C"
        self.assertEqual(out["full"][key], {"positive":"2", "negative":"2", "net":"0"})
        p0, p1 = out["factors"][0]["phases"]
        self.assertTrue(all(p["piecewise_linear_absolute_area_A_V"] == "0" and p["peak_A"] == "1"
                            for p in (p0,p1)))
        self.assertEqual(p0[key], {"positive":"8","negative":"0","net":"8"})
        self.assertEqual(p0[delta], {"positive":"6","negative":"-2","net":"8"})
        self.assertEqual(p1[key], {"positive":"5/4","negative":"17/4","net":"-3"})
        held = audit(raw, [2], report_time_charge=True, max_observed_gap_s="4")
        self.assertEqual(held["full"][key],out["full"][key])
        self.assertIsNone(held["factors"][0]["phases"][0][key])
        held = audit(raw, [2], report_time_charge=True, max_observed_gap_s="3")
        self.assertIsNone(held["full"][key])
        with self.assertRaisesRegex(ValueError,"boolean time-charge"):
            audit(raw, [2], report_time_charge=1)

    def test_piecewise_absolute_area_splits_opposite_polarity_chords(self):
        raw = trace([0, 1, 2, 3, 4], [1, -1, 1, -1, 1])
        key = "piecewise_linear_absolute_area_A_V"
        delta = "piecewise_linear_absolute_area_minus_full_A_V"
        self.assertEqual(audit(raw, [2]), audit(raw, [2], report_piecewise_linear_absolute_area=False))
        out = audit(raw, [2], report_piecewise_linear_absolute_area=True)
        self.assertEqual(out["full"]["absolute_trapezoid_terms_A_V"], "0")
        self.assertEqual(out["full"][key], "2")
        factor = out["factors"][0]
        self.assertEqual([(p[key], p[delta]) for p in factor["phases"]], [("4","2"),("3","1")])
        self.assertEqual(factor[delta+"_range"], {"min":"1","max":"2"})
        held_phase = audit(raw, [2], max_observed_gap_s="1",
                           report_piecewise_linear_absolute_area=True)
        self.assertEqual(held_phase["full"][key], "2")
        self.assertIsNone(held_phase["factors"][0][delta+"_range"])
        self.assertTrue(all(p[key] is None and p["peak_A"]=="1"
                            for p in held_phase["factors"][0]["phases"]))
        held_source = audit(raw, [2], max_observed_gap_s="0.9",
                            report_piecewise_linear_absolute_area=True)
        self.assertIsNone(held_source["full"][key])
        with self.assertRaisesRegex(ValueError, "boolean"):
            audit(raw, [2], report_piecewise_linear_absolute_area=1)

    def test_polygonal_area_local_error_survives_exact_global_cancellation(self):
        raw = trace([0, 1, 2, 3, 4], [-4, -4, -3, 0, 1])
        out = audit(raw, [2], report_piecewise_linear_absolute_area=True)
        phase = out["factors"][0]["phases"][0]
        self.assertEqual(phase["piecewise_linear_absolute_area_A_V"], "19/2")
        self.assertEqual(phase["piecewise_linear_absolute_area_minus_full_A_V"], "0")
        self.assertEqual(phase["piecewise_linear_absolute_chord_error_sum_A_V"], "1")
        self.assertEqual(phase["piecewise_linear_absolute_chord_error_max_A_V"], "1/2")
        self.assertEqual(phase["piecewise_linear_absolute_worst_chord"],
                         dict(chord_ordinals=[1,3],thinned_area_A_V="7",recorded_area_A_V="15/2"))
        held = audit(raw, [2], max_observed_gap_s="1",
                     report_piecewise_linear_absolute_area=True)["factors"][0]
        self.assertIsNone(held["piecewise_linear_absolute_chord_error_max_A_V_range"])
        self.assertIsNone(held["phases"][0]["piecewise_linear_absolute_worst_chord"])
        self.assertEqual(held["phases"][0]["peak_A"], "4")

    def test_polarity_area_exposes_transfer_hidden_by_equal_integrals(self):
        raw = trace([0, 0, 1, 0, 0], [-2, -1, 0, 1, 0])
        key = "piecewise_linear_area_by_current_polarity_A_V"
        delta = "piecewise_linear_area_by_current_polarity_minus_full_A_V"
        out = audit(raw,[2],report_piecewise_linear_absolute_area=True)
        full, phase = out["full"], out["factors"][0]["phases"][0]
        for k in ("area_A_V","piecewise_linear_absolute_area_A_V","peak_A"):
            self.assertEqual(full[k],phase[k])
        self.assertEqual(full[key],dict(positive="1/2",negative="1/2"))
        self.assertEqual(phase[key],dict(positive="0",negative="1"))
        self.assertEqual(phase[delta],dict(positive="-1/2",negative="1/2"))
        held_phase = audit(raw,[2],max_observed_gap_s="1",
                           report_piecewise_linear_absolute_area=True)
        self.assertIsNone(held_phase["factors"][0]["phases"][0][key])
        self.assertIsNone(held_phase["factors"][0]["phases"][0][delta])
        held_source = audit(raw,[2],max_observed_gap_s="0.5",
                            report_piecewise_linear_absolute_area=True)
        self.assertIsNone(held_source["full"][key])
        self.assertNotIn(key,audit(raw,[2])["full"])

    def test_piecewise_absolute_area_replays_direct_chord_primitive(self):
        from itertools import product

        def exact(points):
            total = Fraction(0)
            for (x,y),(u,v) in zip(points, points[1:]):
                c = v-y
                root = -Fraction(y,c) if c else None
                ticks = [0, root, 1] if root is not None and 0 < root < 1 else [0,1]
                total += abs(u-x)*sum(abs(y*(b-a)+Fraction(c,2)*(b*b-a*a))
                                      for a,b in zip(ticks,ticks[1:]))
            return total

        def polarity(points, absolute):
            neutral = sum(Fraction(abs(u-x)*(y+v),2) for (x,y),(u,v) in zip(points,points[1:]))
            return (absolute+neutral)/2, (absolute-neutral)/2

        polarity_key = "piecewise_linear_area_by_current_polarity_A_V"
        polarity_delta_key = "piecewise_linear_area_by_current_polarity_minus_full_A_V"
        for volts in ([0,2,1,-3,2],[1,1,-2,3,3]):
            for current in product((-2,0,1), repeat=5):
                points = list(zip(volts,current))
                out = audit(trace(volts,current),[2,3],report_piecewise_linear_absolute_area=True)
                key = "piecewise_linear_absolute_area_A_V"
                expected = exact(points)
                base = polarity(points,expected)
                self.assertEqual(tuple(map(Fraction,out["full"][polarity_key].values())),base)
                self.assertEqual(Fraction(out["full"][key]),expected)
                self.assertGreaterEqual(expected,Fraction(out["full"]["absolute_trapezoid_terms_A_V"]))
                for report in out["factors"]:
                    k = report["factor"]
                    for item in report["phases"]:
                        indices = [j for j in range(5) if j in (0,4) or j % k == item["phase"]]
                        keep = [points[j] for j in indices]
                        local = []
                        for i,j in zip(indices, indices[1:]):
                            thin, full = exact([points[i],points[j]]), exact(points[i:j+1])
                            local.append((abs(thin-full), [i+1,j+1], thin, full))
                        err, ordinals, thin, full = max(local, key=lambda item:item[0])
                        self.assertEqual(Fraction(item["piecewise_linear_absolute_chord_error_sum_A_V"]),
                                         sum(x[0] for x in local))
                        self.assertEqual(Fraction(item["piecewise_linear_absolute_chord_error_max_A_V"]),err)
                        self.assertEqual(item["piecewise_linear_absolute_worst_chord"],
                                         dict(chord_ordinals=ordinals,thinned_area_A_V=str(thin),
                                              recorded_area_A_V=str(full)))
                        v = exact(keep)
                        parts = polarity(keep,v)
                        self.assertEqual(tuple(map(Fraction,item[polarity_key].values())),parts)
                        self.assertEqual(tuple(map(Fraction,item[polarity_delta_key].values())),
                                         tuple(x-y for x,y in zip(parts,base)))
                        self.assertEqual(Fraction(item[key]),v)
                        self.assertEqual(Fraction(item["piecewise_linear_absolute_area_minus_full_A_V"]),
                                         v-expected)

    def test_piecewise_area_exact_work_cap_and_frozen_cli(self):
        from unittest.mock import patch

        raw = trace([0,1,2,3,4],[1,-2,4,-8,16])
        with patch("tools.audit_trace_phase_decimation.MAX_LINEAR_ABSOLUTE_AREA_BITS", 3):
            with self.assertRaisesRegex(ValueError, "exact rational work limit"):
                audit(raw,[2], report_piecewise_linear_absolute_area=True)
            with self.assertRaisesRegex(ValueError, "exact rational work limit"):
                audit(raw,[2], report_time_charge=True)
            self.assertIn("full", audit(raw,[2]))
        with tempfile.TemporaryDirectory() as tmp:
            trace_path, plan_path = Path(tmp)/"trace.csv", Path(tmp)/"plan.json"
            trace_path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            plan = dict(trace_sha256=digest,factors=[2],report_piecewise_linear_absolute_area=True,
                        report_time_charge=True)
            plan_bytes = json.dumps(plan).encode()
            plan_path.write_bytes(plan_bytes)
            cli = Path(__file__).resolve().parents[1]/"tools/audit_trace_phase_decimation.py"
            args = [sys.executable,str(cli),str(trace_path),str(plan_path),
                    "--expected-trace-sha256",digest,"--expected-plan-sha256",
                    hashlib.sha256(plan_bytes).hexdigest()]
            out = subprocess.run(args,check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(out.stdout)["full"]["piecewise_linear_absolute_area_A_V"],
                             "25/2")
            self.assertEqual(json.loads(out.stdout)["full"]["piecewise_linear_time_charge_C"],
                             {"positive":"15/2", "negative":"5", "net":"5/2"})
            plan["report_piecewise_linear_absolute_area"] = False
            plan_path.write_text(json.dumps(plan))
            bad = subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(bad.returncode,2)
            self.assertIn("external SHA-256 mismatch",bad.stderr)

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

    def test_exact_omitted_current_witness_when_legacy_summaries_agree(self):
        raw = trace([0]*5, [4, 0, 4, 0, 4])
        legacy = audit(raw, [2])
        self.assertEqual(legacy, audit(raw, [2], report_omitted_current_residual=False))
        report = audit(raw, [2], report_omitted_current_residual=True)["factors"][0]
        self.assertEqual(report["area_minus_full_A_V_range"], {"min": "0", "max": "0"})
        self.assertEqual(report["peak_fraction_range"], {"min": "1", "max": "1"})
        for phase in report["phases"]:
            self.assertEqual(phase["max_omitted_current_residual_A"], "4")
        self.assertEqual([row["max_omitted_current_residual_record_ordinal"]
                          for row in report["phases"]], [2, 3])
        held = audit(raw, [2], max_observed_gap_s="1",
                     report_omitted_current_residual=True)["factors"][0]
        self.assertIsNone(held["max_omitted_current_residual_A_range"])
        for phase in held["phases"]:
            self.assertIsNone(phase["max_omitted_current_residual_A"])
            self.assertIsNone(phase["max_omitted_current_residual_record_ordinal"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            audit(raw, [2], report_omitted_current_residual=1)

    def test_residual_cap_withholds_only_failing_phase_and_keeps_witness(self):
        raw = trace([0]*5, [4, 0, 4, 4, 4])
        result = audit(raw, [2], max_omitted_current_residual_a="2",
                       report_local_area_distortion=True, report_local_area_variation=True)
        self.assertEqual(result["full"]["omitted_current_residual_cap_A"], "2")
        self.assertEqual(result["full"]["area_A_V"], "0")
        factor = result["factors"][0]
        fail, at_cap = factor["phases"]
        self.assertEqual(factor["integral_qualified_phases"], 1)
        self.assertEqual(fail["integral_support"], "HELD_THINNED_CURRENT_RESIDUAL")
        self.assertIsNone(fail["area_A_V"])
        self.assertIsNone(fail["absolute_chord_area_error_max_A_V"])
        self.assertIsNone(fail["absolute_chord_term_sum_error_max_A_V"])
        self.assertEqual(fail["peak_A"], "4")
        self.assertEqual(fail["max_omitted_current_residual_A"], "4")
        self.assertEqual(fail["max_omitted_current_residual_record_ordinal"], 2)
        self.assertEqual(at_cap["integral_support"], "QUALIFIED")
        self.assertEqual(at_cap["area_A_V"], "0")
        self.assertEqual(at_cap["max_omitted_current_residual_A"], "2")
        self.assertEqual(factor["max_omitted_current_residual_A_range"], {"min":"2", "max":"4"})
        held = audit(raw, [2], max_observed_gap_s="1",
                     max_omitted_current_residual_a="2")["factors"][0]
        self.assertIsNone(held["max_omitted_current_residual_A_range"])
        self.assertTrue(all(p["integral_support"] == "HELD_THINNED_GAP"
                            for p in held["phases"]))
        for bad in ("0", "-1", "1/2", 2, True, [], "inf"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "omitted-current"):
                audit(raw, [2], max_omitted_current_residual_a=bad)

    def test_bias_timing_loss_with_exact_area_and_current_fidelity(self):
        raw = trace([0, ".1", 1, "1.9", 4], [2]*5)
        kwargs = dict(max_observed_gap_s="2", max_observed_voltage_step_v="3",
                      max_omitted_current_residual_a=".1",
                      report_local_area_distortion=True, report_local_area_variation=True,
                      require_recorded_voltage_hold_edges=True)
        baseline = audit(raw, [2], **kwargs)
        self.assertEqual(audit(raw, [2], max_omitted_voltage_residual_v=None, **kwargs), baseline)
        self.assertEqual([row["area_A_V"] for row in baseline["factors"][0]["phases"]], ["8", "8"])
        report = audit(raw, [2], max_omitted_voltage_residual_v=".5", **kwargs)
        factor = report["factors"][0]
        self.assertEqual(report["full"]["omitted_voltage_residual_cap_V"], "1/2")
        self.assertEqual(factor["max_omitted_voltage_residual_V_range"], {"min":"0", "max":"3/5"})
        fail, good = factor["phases"]
        self.assertEqual(fail["integral_support"], "HELD_THINNED_VOLTAGE_RESIDUAL")
        self.assertIsNone(fail["area_A_V"])
        self.assertEqual(fail["peak_A"], "2")
        self.assertEqual(fail["max_omitted_current_residual_A"], "0")
        self.assertEqual(fail["max_omitted_voltage_residual_record_ordinal"], 4)
        self.assertEqual(fail["max_omitted_voltage_residual_chord_ordinals"], [3, 5])
        self.assertEqual(good["integral_support"], "QUALIFIED")
        self.assertIsNone(good["max_omitted_voltage_residual_chord_ordinals"])
        inclusive = audit(raw, [2], max_omitted_voltage_residual_v=".6", **kwargs)
        self.assertEqual(inclusive["factors"][0]["integral_qualified_phases"], 2)
        withheld = audit(raw, [2], max_omitted_voltage_residual_v=".5",
                         max_observed_gap_s="1")["factors"][0]
        self.assertIsNone(withheld["max_omitted_voltage_residual_V_range"])

    def test_voltage_residual_matches_literal_brackets_at_uneven_times(self):
        times = (0, 1, 4, 5, 11, 12)
        for voltage in itertools.product((-1, 0, 1), repeat=6):
            raw = ("time_s,voltage_v,current_a\n" +
                   "".join(f"{t},{v},{i%3}\n" for i,(t,v) in enumerate(zip(times, voltage)))).encode()
            factors = audit(raw, [2, 3, 4], max_omitted_voltage_residual_v="1")["factors"]
            for f in factors:
                for row in f["phases"]:
                    phase = row["phase"]
                    active = {0, 5} | {i for i in range(1, 5) if i % f["factor"] == phase}
                    cases = []
                    for i in sorted(set(range(6))-active):
                        lo = max(j for j in active if j < i)
                        hi = min(j for j in active if j > i)
                        interpolated = Fraction((times[hi]-times[i])*voltage[lo] +
                                                (times[i]-times[lo])*voltage[hi], times[hi]-times[lo])
                        cases.append((abs(voltage[i]-interpolated), i, lo, hi))
                    residual, witness, left, right = max(cases, key=lambda c: c[0])
                    self.assertEqual(Fraction(row["max_omitted_voltage_residual_V"]), residual)
                    self.assertEqual(row["max_omitted_voltage_residual_record_ordinal"],
                                     witness+1 if residual else None)
                    self.assertEqual(row["max_omitted_voltage_residual_chord_ordinals"],
                                     [left+1, right+1] if residual else None)
                    self.assertEqual(row["integral_support"], "HELD_THINNED_VOLTAGE_RESIDUAL"
                                     if residual > 1 else "QUALIFIED")

    def test_omitted_residual_against_literal_uneven_time_coordinates(self):
        times = [0, 1, 3, 5, 9, 14]
        for currents in itertools.product((-2, 0, 1), repeat=len(times)):
            raw = ("time_s,voltage_v,current_a\n" +
                   "".join(f"{t},0,{i}\n" for t, i in zip(times, currents))).encode()
            report = audit(raw, [2, 3, 4], report_omitted_current_residual=True)
            for factor in report["factors"]:
                k = factor["factor"]
                for row in factor["phases"]:
                    retained = [j for j in range(len(times)) if j in (0, len(times)-1)
                                or j % k == row["phase"]]
                    worst, witness = Fraction(0), None
                    for j, t in enumerate(times):
                        if j in retained:
                            continue
                        l = max(r for r in retained if r < j)
                        h = min(r for r in retained if r > j)
                        interp = Fraction(currents[l]*(times[h]-t) +
                                          currents[h]*(t-times[l]), times[h]-times[l])
                        error = abs(interp - currents[j])
                        if error > worst:
                            worst, witness = error, j+1
                    self.assertEqual(Fraction(row["max_omitted_current_residual_A"]), worst)
                    self.assertEqual(row["max_omitted_current_residual_record_ordinal"], witness)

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

    def test_cap_witnesses_distinguish_both_axes_under_source_and_phase_holds(self):
        raw = trace([0, 5, 8, 7, 4, 0, 0], [1]*7, times=[0, 1, 2, 4, 5, 8, 9])
        out = audit(raw, [2], max_observed_gap_s="2", max_observed_voltage_step_v="4")
        self.assertEqual(out["full"]["integral_support"], "HELD_SOURCE_GAP")
        self.assertEqual(out["full"]["largest_observed_gap_chord_ordinals"], [5, 6])
        self.assertEqual(out["full"]["largest_observed_voltage_step_chord_ordinals"], [1, 2])
        first, second = out["factors"][0]["phases"]
        self.assertEqual(first["largest_retained_gap_chord_ordinals"], [5, 7])
        self.assertEqual(first["largest_retained_voltage_step_chord_ordinals"], [1, 3])
        self.assertEqual(second["largest_retained_gap_chord_ordinals"], [4, 6])
        self.assertEqual(second["largest_retained_voltage_step_chord_ordinals"], [4, 6])
        self.assertIsNone(first["area_A_V"])
        held = audit(raw, [2], max_observed_gap_s="3", max_observed_voltage_step_v="5")
        self.assertEqual(held["full"]["integral_support"], "QUALIFIED")
        self.assertEqual(held["factors"][0]["phases"][0]["integral_support"], "HELD_THINNED_GAP")
        legacy = audit(raw, [2])
        self.assertNotIn("largest_observed_gap_chord_ordinals", legacy["full"])
        self.assertNotIn("largest_retained_voltage_step_chord_ordinals",
                         legacy["factors"][0]["phases"][0])

    def test_chord_cap_witnesses_match_exact_earliest_raw_pairs(self):
        times = [0, 1, 2, 4, 6, 7]
        for voltage in itertools.product((-1, 0, 1), repeat=6):
            out = audit(trace(voltage, [1]*6, times=times), [2, 3, 4],
                        max_observed_gap_s="3", max_observed_voltage_step_v="1")
            def check(result, indices, prefix):
                chords = list(zip(indices, indices[1:]))
                gap = max(chords, key=lambda pair: times[pair[1]] - times[pair[0]])
                step = max(chords, key=lambda pair: abs(voltage[pair[1]] - voltage[pair[0]]))
                self.assertEqual(result[f"largest_{prefix}_gap_chord_ordinals"],
                                 [g+1 for g in gap])
                self.assertEqual(result[f"largest_{prefix}_voltage_step_chord_ordinals"],
                                 [g+1 for g in step])
            check(out["full"], range(6), "observed")
            for factor in out["factors"]:
                k = factor["factor"]
                for row in factor["phases"]:
                    indices = [i for i in range(6) if i in (0, 5) or i % k == row["phase"]]
                    check(row, indices, "retained")

    def test_frozen_voltage_step_cap_independent_of_timing_and_other_gates(self):
        raw = trace(["0", ".6", "1.2", "1.3", "1.5"], [1, 2, 8, 4, 1])
        opts = dict(max_observed_gap_s="2", require_recorded_voltage_turns=True,
                    require_recorded_voltage_turn_edges=True,
                    require_recorded_voltage_hold_edges=True,
                    require_recorded_current_crossing_edges=True,
                    report_local_area_distortion=True, report_local_area_variation=True)
        legacy = audit(raw, [2], **opts)
        self.assertEqual(legacy["factors"][0]["integral_qualified_phases"], 2)
        out = audit(raw, [2], max_observed_voltage_step_v=".7", **opts)
        self.assertEqual(out["full"]["largest_observed_voltage_step_v"], "3/5")
        self.assertEqual(out["full"]["voltage_step_cap_v"], "7/10")
        held, kept = out["factors"][0]["phases"]
        self.assertEqual(held["integral_support"], "HELD_THINNED_VOLTAGE_STEP")
        self.assertEqual(held["largest_retained_voltage_step_v"], "6/5")
        self.assertEqual(held["peak_A"], "8")
        self.assertIsNone(held["area_A_V"])
        self.assertIsNone(held["absolute_chord_area_error_sum_A_V"])
        self.assertIsNone(held["absolute_chord_term_sum_error_sum_A_V"])
        self.assertEqual(kept["largest_retained_voltage_step_v"], "7/10")
        self.assertEqual(kept["integral_support"], "QUALIFIED")
        source = audit(raw, [2], max_observed_voltage_step_v=".59")
        self.assertEqual(source["full"]["integral_support"], "HELD_SOURCE_VOLTAGE_STEP")
        self.assertEqual(source["full"]["peak_A"], "8")
        self.assertTrue(all(x["integral_support"] == "HELD_SOURCE_VOLTAGE_STEP"
                            for x in source["factors"][0]["phases"]))
        for bad in (False, "0", "-1", "NaN", 1, "1/2"):
            with self.assertRaisesRegex(ValueError, "observed-voltage-step cap"):
                audit(raw, [2], max_observed_voltage_step_v=bad)

    def test_voltage_caps_against_literal_retained_neighbor_spans(self):
        for volts in itertools.product(range(-1, 2), repeat=5):
            source_step = max(abs(volts[i+1]-volts[i]) for i in range(4))
            for cap in (1, 2):
                out = audit(trace(volts, [1, 2, 3, 4, 5]), [2, 3],
                            max_observed_voltage_step_v=str(cap))
                for f in out["factors"]:
                    for row in f["phases"]:
                        ix = [i for i in range(5) if i in (0, 4) or i % f["factor"] == row["phase"]]
                        retained_step = max(abs(volts[j]-volts[i]) for i, j in zip(ix, ix[1:]))
                        expected = ("HELD_SOURCE_VOLTAGE_STEP" if source_step > cap else
                                    "HELD_THINNED_VOLTAGE_STEP" if retained_step > cap else
                                    "QUALIFIED")
                        self.assertEqual(row["integral_support"], expected)
                        self.assertEqual(row["largest_retained_voltage_step_v"], str(retained_step))
                        self.assertEqual(row["area_A_V"] is None, expected != "QUALIFIED")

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

    def test_zero_net_error_can_hide_local_distortion_even_with_gap_and_turn_policy(self):
        raw = trace([0, 1, 2, 3, 4], [0, 2, 0, -2, 0])
        legacy = audit(raw, [2], max_observed_gap_s="2", require_recorded_voltage_turns=True)
        options = dict(max_observed_gap_s="2", require_recorded_voltage_turns=True,
                       report_local_area_distortion=True)
        p = audit(raw, [2], **options)["factors"][0]["phases"][0]
        self.assertEqual((p["integral_support"], p["area_minus_full_A_V"]), ("QUALIFIED", "0"))
        self.assertEqual(p["absolute_chord_area_error_sum_A_V"], "4")
        self.assertEqual(p["absolute_chord_area_error_max_A_V"], "2")
        self.assertNotIn("absolute_chord_area_error_sum_A_V", legacy["factors"][0]["phases"][0])
        for cap, reason in (("1", "HELD_THINNED_GAP"), ("0.5", "HELD_SOURCE_GAP")):
            result = audit(raw, [2], **dict(options, max_observed_gap_s=cap))["factors"][0]
            self.assertEqual(result["phases"][0]["integral_support"], reason)
            self.assertIsNone(result["phases"][0]["absolute_chord_area_error_sum_A_V"])
            self.assertIsNone(result["absolute_chord_area_error_max_A_V_range"])
        turning = audit(trace([0, 1, 2, 1, 0], [0, 2, 8, 4, 0]), [2], **options)
        self.assertIsNone(turning["factors"][0]["phases"][1]["absolute_chord_area_error_max_A_V"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            audit(raw, [2], report_local_area_distortion=1)

    def test_exact_local_distortion_against_direct_recorded_segments(self):
        for volts in itertools.product(range(3), repeat=5):
            currents = [Fraction(x) for x in ("-1/10", "3/2", "4", "-1", "2")]
            result = audit(trace(volts, ["-.1", "1.5", "4", "-1", "2"]), [2, 3],
                           report_local_area_distortion=True)
            for factor in result["factors"]:
                sums, maxima = [], []
                for p in factor["phases"]:
                    keep = [0, *(j for j in (1, 2, 3) if j % factor["factor"] == p["phase"]), 4]
                    d = []
                    for i, j in zip(keep, keep[1:]):
                        thin = (volts[j]-volts[i]) * (currents[j]+currents[i]) / 2
                        original = sum((volts[h+1]-volts[h]) * (currents[h+1]+currents[h]) / 2
                                       for h in range(i, j))
                        d.append(thin-original)
                    self.assertEqual(Fraction(p["area_minus_full_A_V"]), sum(d))
                    sums.append(sum(map(abs, d)))
                    maxima.append(max(map(abs, d)))
                    self.assertEqual(Fraction(p["absolute_chord_area_error_sum_A_V"]), sums[-1])
                    self.assertEqual(Fraction(p["absolute_chord_area_error_max_A_V"]), maxima[-1])
                for key, samples in (("sum", sums), ("max", maxima)):
                    self.assertEqual(factor[f"absolute_chord_area_error_{key}_A_V_range"],
                                     {"min": str(min(samples)), "max": str(max(samples))})

    def test_opposing_recorded_terms_hidden_inside_one_chord(self):
        raw = trace(range(5), [0, 1, -1, 0, 0])
        options = dict(max_observed_gap_s="3", require_recorded_voltage_turns=True,
                       report_local_area_distortion=True)
        old = audit(raw, [3], **options)["factors"][0]["phases"][0]
        f = audit(raw, [3], **options, report_local_area_variation=True)["factors"][0]
        p = f["phases"][0]
        self.assertEqual(p["integral_support"], "QUALIFIED")
        self.assertEqual(p["area_minus_full_A_V"], "0")
        self.assertEqual(p["absolute_chord_area_error_sum_A_V"], "0")
        self.assertEqual(p["absolute_chord_term_sum_error_sum_A_V"], "1")
        self.assertEqual(p["absolute_chord_term_sum_error_max_A_V"], "1")
        self.assertNotIn("absolute_chord_term_sum_error_sum_A_V", old)
        for cap in ("2", "0.5"):
            held = audit(raw, [3], **dict(options, max_observed_gap_s=cap),
                         report_local_area_variation=True)["factors"][0]["phases"][0]
            self.assertIsNone(held["absolute_chord_term_sum_error_sum_A_V"])
            self.assertIsNone(held["absolute_chord_term_sum_error_max_A_V"])
        turning = audit(trace([0, 1, 2, 1, 0], [0, 2, 8, 4, 0]), [2],
                        **options, report_local_area_variation=True)
        self.assertIsNone(turning["factors"][0]["phases"][1]["absolute_chord_term_sum_error_max_A_V"])

    def test_exact_local_variation_against_direct_signed_term_partition(self):
        for volts in itertools.product(range(3), repeat=5):
            currents = [-2, 3, 8, -2, 4]
            out = audit(trace(volts, currents), [2, 3], report_local_area_variation=True)
            for f in out["factors"]:
                sums, maxima = [], []
                for p in f["phases"]:
                    retained = [0, *(j for j in (1, 2, 3) if j % f["factor"] == p["phase"]), 4]
                    errors = []
                    for i, j in zip(retained, retained[1:]):
                        fine = [(volts[h+1] - volts[h]) * (currents[h+1] + currents[h])
                                for h in range(i, j)]
                        positive = sum(z for z in fine if z > 0)
                        negative = -sum(z for z in fine if z < 0)
                        doubled_chord = (volts[j] - volts[i]) * (currents[j] + currents[i])
                        errors.append(Fraction(abs(abs(doubled_chord) - positive - negative), 2))
                    sums.append(sum(errors))
                    maxima.append(max(errors))
                    self.assertEqual(Fraction(p["absolute_chord_term_sum_error_sum_A_V"]), sums[-1])
                    self.assertEqual(Fraction(p["absolute_chord_term_sum_error_max_A_V"]), maxima[-1])
                for mode, distribution in (("sum", sums), ("max", maxima)):
                    self.assertEqual(f[f"absolute_chord_term_sum_error_{mode}_A_V_range"],
                                     {"min": str(min(distribution)), "max": str(max(distribution))})

    def test_declared_path_boundary_not_inferred_from_gap_turn_or_area(self):
        raw = trace(range(5), [0, 1, 2, 3, 4])
        options = dict(max_observed_gap_s="2", require_recorded_voltage_turns=True,
                       report_local_area_distortion=True, report_local_area_variation=True)
        base = audit(raw, [2], **options)["factors"][0]
        self.assertEqual([p["area_minus_full_A_V"] for p in base["phases"]], ["0", "0"])
        out = audit(raw, [2], required_path_record_ordinals=[3], **options)
        self.assertEqual(out["full"]["required_path_record_ordinals"], [3])
        f = out["factors"][0]
        kept, held = f["phases"]
        self.assertEqual((f["integral_qualified_phases"], f["total_phases"]), (1, 2))
        self.assertEqual((kept["missed_required_path_records"], held["missed_required_path_records"]),
                         (0, 1))
        self.assertEqual(held["integral_support"], "HELD_MISSING_REQUIRED_PATH_RECORD")
        for key in ("area_A_V", "area_minus_full_A_V", "normalized_absolute_area_error",
                    "absolute_chord_area_error_sum_A_V", "absolute_chord_term_sum_error_sum_A_V"):
            self.assertIsNone(held[key])
        self.assertEqual([p["peak_A"] for p in f["phases"]], [p["peak_A"] for p in base["phases"]])
        infeasible = audit(raw, [2], required_path_record_ordinals=[3, 2], **options)["factors"][0]
        self.assertEqual((infeasible["integral_qualified_phases"], infeasible["total_phases"]), (0, 2))
        self.assertIsNone(infeasible["area_minus_full_A_V_range"])
        for bad in ([], [1], [5], [6], [True], [2, 2], [2.0], "2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "interior data-record"):
                audit(raw, [2], required_path_record_ordinals=bad)

    def test_path_ordinals_against_explicit_retained_record_oracle(self):
        for n in range(4, 10):
            raw = trace(range(n), [2] * n)
            for subset in itertools.product((False, True), repeat=n-2):
                ordinals = {j for j, keep in enumerate(subset, 2) if keep}
                if not ordinals:
                    continue
                out = audit(raw, list(range(2, n-1)),
                            required_path_record_ordinals=sorted(ordinals))
                for factor in out["factors"]:
                    for phase in factor["phases"]:
                        retained = {1, n} | set(range(phase["phase"]+1, n, factor["factor"]))
                        missed = len(ordinals - retained)
                        self.assertEqual(phase["missed_required_path_records"], missed)
                        self.assertEqual(phase["area_A_V"] is None, missed > 0)
                        self.assertEqual(phase["peak_A"], "2")

    def test_turn_plateau_midpoint_does_not_preserve_recorded_edges(self):
        raw = trace([0, 1, 1, 1, 0], [0, 1, 8, 3, 0])
        options = dict(require_recorded_voltage_turns=True, max_observed_gap_s="2",
                       report_local_area_distortion=True, report_local_area_variation=True)
        legacy = audit(raw, [2], **options)
        self.assertEqual(legacy, audit(raw, [2], require_recorded_voltage_turn_edges=False,
                                       **options))
        before = legacy["factors"][0]
        self.assertEqual(before["integral_qualified_phases"], 2)
        out = audit(raw, [2], require_recorded_voltage_turn_edges=True, **options)
        self.assertEqual(out["full"]["recorded_voltage_turn_edges"], 2)
        f = out["factors"][0]
        held, kept = f["phases"]
        self.assertEqual(f["integral_qualified_phases"], 1)
        self.assertEqual(held["missed_recorded_voltage_turns"], 0)
        self.assertEqual(held["missed_recorded_voltage_turn_edges"], 2)
        self.assertEqual(held["integral_support"], "HELD_MISSING_RECORDED_VOLTAGE_TURN_EDGE")
        self.assertEqual(kept["missed_recorded_voltage_turn_edges"], 0)
        self.assertEqual(kept["integral_support"], "QUALIFIED")
        self.assertEqual(held["peak_A"], "8")
        self.assertEqual(f["peak_fraction_range"], before["peak_fraction_range"])
        for key in ("area_A_V", "area_minus_full_A_V", "normalized_absolute_area_error",
                    "absolute_chord_area_error_sum_A_V", "absolute_chord_term_sum_error_sum_A_V"):
            self.assertIsNone(held[key])
        for bad in (None, 1, "true"):
            with self.assertRaisesRegex(ValueError, "boolean .*edge"):
                audit(raw, [2], require_recorded_voltage_turn_edges=bad)

    def test_turn_edges_against_direct_flanked_spans_and_retained_set(self):
        for volts in itertools.product(range(3), repeat=6):
            edges = set()
            for lo in range(1, 5):
                for hi in range(lo, 5):
                    level = volts[lo]
                    if (all(v == level for v in volts[lo:hi+1])
                            and (volts[lo-1]-level) * (volts[hi+1]-level) > 0):
                        edges.update((lo, hi))
            out = audit(trace(volts, [1, -2, 3, 4, -5, 6]), [2, 3, 4],
                        require_recorded_voltage_turn_edges=True)
            self.assertEqual(out["full"]["recorded_voltage_turn_edges"], len(edges))
            for f in out["factors"]:
                for p in f["phases"]:
                    retained = {0, 5} | {i for i in range(1, 5)
                                         if i % f["factor"] == p["phase"]}
                    self.assertEqual(p["missed_recorded_voltage_turn_edges"], len(edges-retained))
                    self.assertEqual(p["area_A_V"] is None, not edges <= retained)

    def test_monotone_dwell_edges_keep_recorded_current_change_off_spanning_chord(self):
        raw = trace([0, 1, 1, 1, 2], [0, 0, 10, 4, 4])
        options = dict(require_recorded_voltage_turn_edges=True, max_observed_gap_s="2",
                       report_local_area_distortion=True, report_local_area_variation=True)
        legacy = audit(raw, [2], **options)
        self.assertEqual(legacy, audit(raw, [2], require_recorded_voltage_hold_edges=False,
                                       **options))
        self.assertEqual(legacy["full"]["recorded_voltage_turn_edges"], 0)
        self.assertEqual(legacy["full"]["area_A_V"], "4")
        self.assertEqual(legacy["factors"][0]["phases"][0]["area_A_V"], "12")
        out = audit(raw, [2], require_recorded_voltage_hold_edges=True, **options)
        self.assertEqual(out["full"]["recorded_voltage_hold_edges"], 2)
        f = out["factors"][0]
        held, kept = f["phases"]
        self.assertEqual(held["missed_recorded_voltage_hold_edges"], 2)
        self.assertEqual(held["integral_support"], "HELD_MISSING_RECORDED_VOLTAGE_HOLD_EDGE")
        for key in ("area_A_V", "area_minus_full_A_V", "normalized_absolute_area_error",
                    "absolute_chord_area_error_sum_A_V", "absolute_chord_term_sum_error_sum_A_V"):
            self.assertIsNone(held[key])
        self.assertEqual(held["peak_A"], "10")
        self.assertEqual(kept["missed_recorded_voltage_hold_edges"], 0)
        self.assertEqual(kept["area_A_V"], "4")
        self.assertEqual(f["integral_qualified_phases"], 1)
        for bad in (None, 1, "true"):
            with self.assertRaisesRegex(ValueError, "boolean .*hold-edge"):
                audit(raw, [2], require_recorded_voltage_hold_edges=bad)

    def test_hold_edges_against_all_flat_span_endpoints_and_explicit_retained_set(self):
        for volts in itertools.product(range(3), repeat=6):
            edges = set()
            for lo in range(5):
                for hi in range(lo + 1, 6):
                    if (len(set(volts[lo:hi+1])) == 1
                            and (lo == 0 or volts[lo-1] != volts[lo])
                            and (hi == 5 or volts[hi+1] != volts[hi])):
                        edges.update((lo, hi))
            out = audit(trace(volts, [1, -2, 3, 4, -5, 6]), [2, 3, 4],
                        require_recorded_voltage_hold_edges=True)
            self.assertEqual(out["full"]["recorded_voltage_hold_edges"], len(edges))
            for f in out["factors"]:
                for p in f["phases"]:
                    retained = {0, 5} | {i for i in range(1, 5)
                                         if i % f["factor"] == p["phase"]}
                    self.assertEqual(p["missed_recorded_voltage_hold_edges"], len(edges-retained))
                    self.assertEqual(p["area_A_V"] is None, not edges <= retained)

    def test_current_crossing_witness_disappears_with_monotone_voltage(self):
        raw = trace([0, 1, 2, 3, 4], [1, -5, -1, -1, -1])
        opts = dict(max_observed_gap_s="2", require_recorded_voltage_turn_edges=True,
                    require_recorded_voltage_hold_edges=True, report_local_area_variation=True)
        legacy = audit(raw, [2], **opts)
        self.assertEqual(legacy["factors"][0]["integral_qualified_phases"], 2)
        self.assertEqual(legacy, audit(raw, [2], require_recorded_current_crossing_edges=False, **opts))
        report = audit(raw, [2], require_recorded_current_crossing_edges=True, **opts)
        self.assertEqual(report["full"]["recorded_current_crossing_edges"], 2)
        held, kept = report["factors"][0]["phases"]
        self.assertEqual(held["missed_recorded_current_crossing_edges"], 1)
        self.assertEqual(held["integral_support"], "HELD_MISSING_RECORDED_CURRENT_CROSSING_EDGE")
        self.assertIsNone(held["area_A_V"])
        self.assertIsNone(held["absolute_chord_term_sum_error_sum_A_V"])
        self.assertEqual(held["peak_A"], "1")
        self.assertEqual(kept["integral_support"], "QUALIFIED")
        self.assertEqual(kept["peak_A"], "5")
        self.assertEqual(report["factors"][0]["integral_qualified_phases"], 1)

    def test_current_crossing_edges_against_pair_and_flat_run_oracle(self):
        for amps in itertools.product((-1, 0, 1), repeat=6):
            edges = set()
            for lo in range(5):
                for hi in range(lo+1, 6):
                    if amps[lo]*amps[hi] == -1 and not any(amps[lo+1:hi]):
                        edges.update((lo, hi, lo+1, hi-1))
            report = audit(trace(list(range(6)), amps), [2, 3, 4],
                           require_recorded_current_crossing_edges=True)
            self.assertEqual(report["full"]["recorded_current_crossing_edges"], len(edges))
            for f in report["factors"]:
                for phase in f["phases"]:
                    keep = {0, 5} | {i for i in range(1, 5)
                                      if i % f["factor"] == phase["phase"]}
                    self.assertEqual(phase["missed_recorded_current_crossing_edges"],
                                     len(edges-keep))
                    self.assertEqual(phase["area_A_V"] is None, not edges <= keep)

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
            edges = run(tr_pin, require_recorded_voltage_turn_edges=True)
            self.assertEqual(edges.returncode, 0, edges.stderr)
            self.assertEqual(json.loads(edges.stdout)["full"]["recorded_voltage_turn_edges"], 1)
            holds = run(tr_pin, require_recorded_voltage_hold_edges=True)
            self.assertEqual(holds.returncode, 0, holds.stderr)
            self.assertEqual(json.loads(holds.stdout)["full"]["recorded_voltage_hold_edges"], 0)
            crossing = run(tr_pin, require_recorded_current_crossing_edges=True)
            self.assertEqual(crossing.returncode, 0, crossing.stderr)
            self.assertEqual(json.loads(crossing.stdout)["full"]["recorded_current_crossing_edges"], 0)
            step = run(tr_pin, max_observed_voltage_step_v="1")
            self.assertEqual(step.returncode, 0, step.stderr)
            self.assertEqual(json.loads(step.stdout)["full"]["voltage_step_cap_v"], "1")
            residual = run(tr_pin, max_omitted_current_residual_a="1")
            self.assertEqual(residual.returncode, 0, residual.stderr)
            self.assertEqual(json.loads(residual.stdout)["full"]["omitted_current_residual_cap_A"], "1")
            voltage_residual = run(tr_pin, max_omitted_voltage_residual_v=".5")
            self.assertEqual(voltage_residual.returncode, 0, voltage_residual.stderr)
            self.assertEqual(json.loads(voltage_residual.stdout)["full"]["omitted_voltage_residual_cap_V"], "1/2")
            local = run(tr_pin, report_local_area_distortion=True)
            self.assertEqual(local.returncode, 0, local.stderr)
            self.assertIn("absolute_chord_area_error_sum_A_V",
                          json.loads(local.stdout)["factors"][0]["phases"][0])
            variation = run(tr_pin, report_local_area_variation=True)
            self.assertEqual(variation.returncode, 0, variation.stderr)
            self.assertIn("absolute_chord_term_sum_error_sum_A_V",
                          json.loads(variation.stdout)["factors"][0]["phases"][0])
            anchor = run(tr_pin, required_path_record_ordinals=[3])
            self.assertEqual(anchor.returncode, 0, anchor.stderr)
            self.assertEqual(json.loads(anchor.stdout)["full"]["required_path_record_ordinals"], [3])
            for bad in (run("0" * 64), run(tr_pin, mutate=True),
                        run(tr_pin, required_path_record_ordinals=None),
                        run(tr_pin, mutate=True, required_path_record_ordinals=[3]),
                        run(tr_pin, require_recorded_voltage_turns=None),
                        run(tr_pin, require_recorded_voltage_turn_edges=None),
                        run(tr_pin, mutate=True, require_recorded_voltage_turn_edges=True),
                        run(tr_pin, require_recorded_voltage_hold_edges=None),
                        run(tr_pin, mutate=True, require_recorded_voltage_hold_edges=True),
                        run(tr_pin, require_recorded_current_crossing_edges=1),
                        run(tr_pin, mutate=True, require_recorded_current_crossing_edges=True),
                        run(tr_pin, max_observed_voltage_step_v=None),
                        run(tr_pin, mutate=True, max_observed_voltage_step_v="1"),
                        run(tr_pin, report_local_area_distortion=None),
                        run(tr_pin, report_local_area_variation=1),
                        run(tr_pin, report_omitted_current_residual=None),
                        run(tr_pin, max_omitted_current_residual_a=None),
                        run(tr_pin, max_omitted_voltage_residual_v=None),
                        run(tr_pin, max_omitted_voltage_residual_v="-1"),
                        run(tr_pin, mutate=True, max_omitted_voltage_residual_v="1"),
                        run(tr_pin, mutate=True, max_omitted_current_residual_a="1")):
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, "")
            tr.write_bytes(raw + b" ")
            self.assertEqual(run(tr_pin).returncode, 2)


if __name__ == "__main__":
    unittest.main()
