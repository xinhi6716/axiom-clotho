from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.audit_trace_phase_decimation import audit

DWELL = "piecewise_linear_time_above_current_s"
DELTA = "piecewise_linear_time_above_current_minus_full_s"
THRESHOLD = "current_dwell_threshold_a"
EPISODES = "piecewise_linear_above_current_episodes"
E_DELTA = EPISODES + "_minus_full"
ENVELOPE = "piecewise_linear_above_current_envelope"
SHIFT = ENVELOPE + "_minus_full_s"
CENTROID = "piecewise_linear_above_current_centroid_elapsed_s"
C_DELTA = "piecewise_linear_above_current_centroid_minus_full_s"
WIN = "piecewise_linear_above_current_window"
WINDOW = "current_dwell_window_elapsed_s"


def trace(times, currents):
    return ("time_s,voltage_v,current_a\n" + "".join(
        f"{t},0,{i}\n" for t, i in zip(times, currents, strict=True))).encode()


def oracle(times, values, indices, threshold, *, centroid=False, window=()):
    total = first_moment = Q(0)
    origin = Q(times[indices[0]])
    for n, m in zip(indices, indices[1:]):
        t, u = Q(times[n]), Q(times[m])
        x, y = Q(values[n]), Q(values[m])
        slope = (y - x) / (u - t)
        knots = [t, u]
        if slope:
            cross = t + (threshold - x) / slope
            if t < cross < u:
                knots.insert(1, cross)
        knots = sorted(set(knots + [origin + edge for edge in window if t < origin + edge < u]))
        for a, b in zip(knots, knots[1:]):
            mid = (a+b)/2
            if ((not window or window[0] < mid-origin < window[1])
                    and x + slope * (mid-t) > threshold):
                total += b-a
                first_moment += (b-origin)**2/2 - (a-origin)**2/2
    return (first_moment / total if total else None) if centroid else total


def connected_episode_oracle(times, values, indices, threshold):
    pieces = []
    for n, m in zip(indices, indices[1:]):
        t, u = Q(times[n]), Q(times[m])
        x, y = Q(values[n])-threshold, Q(values[m])-threshold
        if max(x, y) <= 0:
            continue
        a = t if x >= 0 else t+(u-t)*(-x)/(y-x)
        b = u if y >= 0 else u-(u-t)*(-y)/(x-y)
        # The contact point connects adjacent pieces only if it belongs
        # to the strict superlevel set. Crossings themselves are excluded.
        if pieces and pieces[-1][1] == a and x > 0:
            pieces[-1] = (pieces[-1][0], b)
        else:
            pieces.append((a,b))
    return len(pieces)


def envelope_oracle(times, values, indices, threshold):
    # Subdivide at every exact threshold root and classify open spans
    # by their midpoint, independent of the producer's first/last vertex.
    pieces = []
    for i, j in zip(indices, indices[1:]):
        a, b = Q(times[i]), Q(times[j])
        x, y = Q(values[i]), Q(values[j])
        slope = (y - x) / (b - a)
        knots = [a, b]
        if slope:
            root = a + (threshold-x)/slope
            if a < root < b:
                knots.insert(1, root)
        for u, v in zip(knots, knots[1:]):
            f = lambda t: x + slope * (t-a)
            if f((u+v)/2) > threshold:
                pieces.append((u, v, f(u) > threshold, f(v) > threshold))
    if not pieces:
        return {"status": "EMPTY_STRICT_SUPERLEVEL_SET"}
    return {"status": "NONEMPTY_STRICT_SUPERLEVEL_SET",
            "infimum_s": str(pieces[0][0]), "supremum_s": str(pieces[-1][1]),
            "infimum_included": pieces[0][2], "supremum_included": pieces[-1][3]}


def zero_piece(lo, hi, left=True, right=True):
    return dict(lower_a=lo,upper_a=hi,lower_included=left,upper_included=right)


class TraceThresholdDwellTests(unittest.TestCase):
    def test_band_plateau_can_bound_an_unattained_difference(self):
        raw = trace(range(5), (0,0,0,1,1))
        key = "piecewise_linear_dwell_delta_threshold_band"
        band = "current_dwell_threshold_band_a"
        one = audit(raw,[2],**{band:["0","2"]})["factors"][0]["phases"][0][key]
        self.assertEqual(one, {"status":"QUALIFIED","bounds_s":[
            {"dwell_delta_s":"-1","threshold_a":"1","side":"LEFT_LIMIT"},
            {"dwell_delta_s":"0","threshold_a":"0","side":"EXACT"},
        ], "zero_attainability":{"status":"ATTAINABLE","threshold_a":"0",
                                 "threshold_support":[zero_piece("0","0"),zero_piece("1","2")]}})
        same = audit(raw,[2],**{band:["1","1"]})["factors"][0]["phases"][0][key]
        self.assertEqual([d["dwell_delta_s"] for d in same["bounds_s"]],["0","0"])

    def test_band_zero_requires_a_real_threshold_not_a_jump_or_limit(self):
        key = "piecewise_linear_dwell_delta_threshold_band"
        cases = [
            ((-2,-2,-1,1,-1), ("-2","1/2"), None),
            ((-2,-2,-1,-1,1), ("0","1"), None),
            ((-2,-2,0,0,-2), ("-1","1/2"), "-1"),
        ]
        for levels, limits, witness in cases:
            with self.subTest(levels=levels):
                raw = trace(range(5), levels)
                phase = audit(raw,[2],current_dwell_threshold_band_a=["-1.5",".5"])[
                    "factors"][0]["phases"][0][key]
                self.assertEqual(tuple(x["dwell_delta_s"] for x in phase["bounds_s"]),limits)
                self.assertEqual(phase["zero_attainability"],{
                    "status":"ATTAINABLE" if witness is not None else "UNATTAINABLE",
                    "threshold_a":witness,
                    "threshold_support":[zero_piece("-1","-1"),zero_piece("0","1/2")]
                    if witness is not None else []})
        # A degenerate closed band includes its exact threshold but not its
        # left limit, even if a plateau ends there.
        raw = trace(range(5), cases[1][0])
        phase = audit(raw,[2],current_dwell_threshold_band_a=["-1","-1"])[
            "factors"][0]["phases"][0][key]
        self.assertEqual(phase["zero_attainability"],{
            "status":"UNATTAINABLE","threshold_a":None,"threshold_support":[]})

    def test_band_zero_support_retains_open_plateau_edge_and_disconnected_points(self):
        key = "piecewise_linear_dwell_delta_threshold_band"
        def support(currents):
            r = audit(trace(range(5),currents),[2],current_dwell_threshold_band_a=["-3","2"])
            return r["factors"][0]["phases"][0][key]["zero_attainability"]["threshold_support"]
        self.assertEqual(support((-2,-2,-2,-2,-1)),
                         [zero_piece("-3","-2",right=False),zero_piece("-1","2")])
        self.assertEqual(support((-2,-1,-1,0,0)),
                         [zero_piece("-3","-2"),zero_piece("-1","-1"),zero_piece("0","2")])
        self.assertEqual(support((0,0,0,0,0)),[zero_piece("-3","2")])

    def test_band_exact_bounds_from_independent_open_cell_extrapolation(self):
        band = "current_dwell_threshold_band_a"
        key = "piecewise_linear_dwell_delta_threshold_band"
        times = [1,2,4,5,9]
        for currents in product((-1,0,1), repeat=5):
            raw = trace(times,currents)
            for window in ((),(Q(1,2),Q(5))):
                extra = {WINDOW:[".5","5"]} if window else {}
                got = audit(raw,[2],**{band:["-.5","1"], **extra})
                for phase, ret in enumerate(([0,2,4],[0,1,3,4])):
                    def diff(h):
                        return (oracle(times,currents,ret,h,window=window) -
                                oracle(times,currents,range(5),h,window=window))
                    levels = {Q(-1,2),Q(1)}
                    for ids in (range(5),ret):
                        for i,j in zip(ids,ids[1:]):
                            a,b = times[i]-times[0],times[j]-times[0]
                            aa,bb = (max(a,window[0]),min(b,window[1])) if window else (a,b)
                            if aa < bb:
                                for t in (aa,bb):
                                    level = currents[i]+Q(currents[j]-currents[i],b-a)*(t-a)
                                    if Q(-1,2) <= level <= Q(1):
                                        levels.add(level)
                    k = sorted(levels)
                    probes = set(k)
                    possibilities = [diff(h) for h in k]
                    tie = 0 in possibilities
                    for a,b in zip(k,k[1:]):
                        x,y = (2*a+b)/3,(a+2*b)/3
                        xx,yy = diff(x),diff(y)
                        possibilities.append(2*yy-xx)
                        if xx == yy:
                            tie |= xx == 0
                        else:
                            candidate = x - xx*(y-x)/(yy-xx)
                            if a < candidate < b:
                                probes.add(candidate)
                                tie = True
                    r = got["factors"][0]["phases"][phase][key]
                    self.assertEqual([Q(d["dwell_delta_s"]) for d in r["bounds_s"]],
                                     [min(possibilities),max(possibilities)])
                    z = r["zero_attainability"]
                    self.assertEqual(z["status"],"ATTAINABLE" if tie else "UNATTAINABLE")
                    pieces = [(Q(o["lower_a"]),Q(o["upper_a"]),
                               o["lower_included"],o["upper_included"])
                              for o in z["threshold_support"]]
                    previous = None
                    for lo,hi,left,right in pieces:
                        self.assertTrue(k[0] <= lo <= hi <= k[-1])
                        if lo == hi:
                            self.assertTrue(left and right)
                        if previous is not None:
                            end, included = previous
                            self.assertTrue(end < lo or (end==lo and not included and not left))
                        previous = hi,right
                        probes.update((lo,hi))
                    anchors = sorted(probes)
                    probes.update((a+b)/2 for a,b in zip(anchors,anchors[1:]))
                    for h in probes:
                        reported = any((lo < h or (left and h == lo)) and
                                       (h < hi or (right and h == hi))
                                       for lo,hi,left,right in pieces)
                        self.assertEqual(reported,diff(h)==0)
                    if tie:
                        h = Q(z["threshold_a"])
                        self.assertTrue(k[0] <= h <= k[-1])
                        self.assertEqual(diff(h),0)
                    else:
                        self.assertIsNone(z["threshold_a"])

    def test_band_fail_closed_and_preserves_base_on_budget_hold(self):
        raw = trace(range(5),(0,0,0,1,1))
        opts = {"current_dwell_threshold_band_a":["0","2"]}
        key = "piecewise_linear_dwell_delta_threshold_band"
        for invalid in (["2","0"], ["0"], [None,"0"], [0,1]):
            with self.assertRaises(ValueError):
                audit(raw,[2],current_dwell_threshold_band_a=invalid)
        with patch("tools.audit_trace_phase_decimation.MAX_THRESHOLD_BAND_WORK",0):
            got = audit(raw,[2],**opts)
        for p in got["factors"][0]["phases"]:
            self.assertEqual(p.pop(key),{"status":"HOLD_WORK_LIMIT","bounds_s":None,
                                         "zero_attainability":None})
        got["full"].pop("current_dwell_threshold_band_a")
        self.assertEqual(got,audit(raw,[2]))
        outside = audit(raw,[2],current_dwell_window_elapsed_s=["0","5"],**opts)
        self.assertEqual(outside["factors"][0]["phases"][0][key]["status"],
                         "HOLD_WINDOW_OUTSIDE_RECORDED_SPAN")
        self.assertIsNone(outside["factors"][0]["phases"][0][key]["zero_attainability"])

    def test_equal_global_metrics_can_hide_window_specific_underestimation(self):
        values = (1,-2,-2,0,1,1,1,0,-2,-2,1)
        for epoch in (0, 10**20, -(10**20)):
            raw = trace(range(epoch,epoch+len(values)), values)
            r = audit(raw,[2],current_dwell_threshold_a="0",
                      current_dwell_window_elapsed_s=["2","5"])
            full, phase = r["full"], r["factors"][0]["phases"][0]
            self.assertEqual(tuple(full[k] for k in (DWELL,EPISODES,CENTROID,ENVELOPE)),
                             tuple(phase[k] for k in (DWELL,EPISODES,CENTROID,ENVELOPE)))
            self.assertEqual(full[WIN], {"status":"QUALIFIED", "dwell_s":"2"})
            self.assertEqual(phase[WIN], {"status":"QUALIFIED", "dwell_s":"5/3",
                                          "minus_full_s":"-1/3"})
            self.assertNotIn(WIN, audit(raw,[2],current_dwell_threshold_a="0")["full"])

    def test_independent_window_midpoint_clips_both_boundary_and_threshold_crossing(self):
        times = [5,6,8,9,12]
        bounds = (Q("0.5"),Q("3.25"))
        for values in product((-1,0,1), repeat=len(times)):
            for threshold in ("0","0.5"):
                ans = audit(trace(times,values),[2,3],current_dwell_threshold_a=threshold,
                            current_dwell_window_elapsed_s=["0.5","3.25"])
                expected = oracle(times,values,range(len(times)),Q(threshold),window=bounds)
                self.assertEqual(Q(ans["full"][WIN]["dwell_s"]),expected)
                for factor in ans["factors"]:
                    k = factor["factor"]
                    for phase,row in enumerate(factor["phases"]):
                        idx = [0,*[j for j in range(1,4) if j%k==phase],4]
                        dwell = oracle(times,values,idx,Q(threshold),window=bounds)
                        self.assertEqual(Q(row[WIN]["dwell_s"]),dwell)
                        self.assertEqual(Q(row[WIN]["minus_full_s"]),dwell-expected)

    def test_window_exceeds_support_does_not_change_global_or_invent_partial_result(self):
        raw = trace(range(5), [0, 3, 0, 0, 0])
        r = audit(raw,[2],current_dwell_threshold_a="1",current_dwell_window_elapsed_s=["0","4.1"])
        self.assertEqual(r["full"][DWELL],"4/3")
        self.assertEqual(r["full"][WIN],{"status":"HOLD_WINDOW_OUTSIDE_RECORDED_SPAN",
                                        "dwell_s":None})
        self.assertIsNone(r["factors"][0]["phases"][0][WIN]["minus_full_s"])
        r = audit(raw,[2],current_dwell_threshold_a="1",current_dwell_window_elapsed_s=["0","4"],
                  max_observed_gap_s="1")
        self.assertEqual(r["factors"][0]["phases"][0][WIN],
                         {"status":"HOLD_UNQUALIFIED_RECONSTRUCTION","dwell_s":None,
                          "minus_full_s":None})
        for bounds in (["-.1","2"],["1","1"],["2","1"],["0",2],[0,1],["0"],"00"):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                audit(raw,[2],current_dwell_threshold_a="1",current_dwell_window_elapsed_s=bounds)
        with self.assertRaisesRegex(ValueError,"threshold"):
            audit(raw,[2],current_dwell_window_elapsed_s=["0","1"])

    def test_unchanged_dwell_count_and_envelope_can_hide_centroid_shift(self):
        currents = [-1, 0, 1, -1, -1, 1, 1]
        for epoch in (0, 10**20, -(10**20)):
            raw = trace(range(epoch, epoch+7), currents)
            got = audit(raw, [2], current_dwell_threshold_a="0")
            full, phase = got["full"], got["factors"][0]["phases"][0]
            for field in (DWELL, EPISODES, ENVELOPE):
                self.assertEqual(full[field], phase[field])
            self.assertEqual((full[CENTROID], phase[CENTROID], phase[C_DELTA]),
                             ("7/2", "19/6", "-1/3"))
            self.assertNotIn(CENTROID, audit(raw, [2])["full"])

    def test_same_dwell_and_episode_count_can_hide_shifted_boundaries(self):
        raw = trace(range(5), [-2, -2, 1, 0, -2])
        baseline = audit(raw, [2])
        self.assertNotIn(ENVELOPE, baseline["full"])
        result = audit(raw, [2], current_dwell_threshold_a="0")
        full, phase = result["full"], result["factors"][0]["phases"][0]
        self.assertEqual((full[DWELL], phase[DWELL]), ("4/3", "4/3"))
        self.assertEqual((full[EPISODES], phase[EPISODES]), (1, 1))
        self.assertEqual(full[ENVELOPE], {"status": "NONEMPTY_STRICT_SUPERLEVEL_SET",
            "infimum_s": "5/3", "supremum_s": "3",
            "infimum_included": False, "supremum_included": False})
        self.assertEqual(phase[SHIFT], {"infimum": "-1/3", "supremum": "-1/3"})

    def test_envelope_at_trace_edges_empty_and_held_are_distinct(self):
        raw = trace(range(5), [1, 0, -1, 0, 1])
        out = audit(raw, [2], current_dwell_threshold_a="0")
        self.assertEqual(out["full"][ENVELOPE], {"status": "NONEMPTY_STRICT_SUPERLEVEL_SET",
            "infimum_s": "0", "supremum_s": "4",
            "infimum_included": True, "supremum_included": True})
        empty = audit(trace(range(5), [0]*5), [2], current_dwell_threshold_a="0")
        self.assertEqual(empty["full"][ENVELOPE], {"status": "EMPTY_STRICT_SUPERLEVEL_SET"})
        self.assertIsNone(empty["factors"][0]["phases"][0][SHIFT])
        hold = audit(raw, [2], current_dwell_threshold_a="0", max_observed_gap_s=".5")
        self.assertIsNone(hold["full"][ENVELOPE])
        self.assertIsNone(hold["factors"][0]["phases"][0][ENVELOPE])

    def test_unchanged_dwell_can_hide_merger_at_threshold_contact(self):
        raw = trace(range(5), [-2, 0, 2, 0, 1])
        baseline = audit(raw, [2])
        self.assertNotIn(EPISODES, baseline["full"])
        got = audit(raw, [2], current_dwell_threshold_a="0")
        phase = got["factors"][0]["phases"][0]
        self.assertEqual((got["full"][DWELL], phase[DWELL]), ("3", "3"))
        self.assertEqual((got["full"][EPISODES], phase[EPISODES], phase[E_DELTA]), (2, 1, -1))
        plateau = audit(trace(range(5), [1,0,0,1,1]), [2], current_dwell_threshold_a="0")
        self.assertEqual(plateau["full"][EPISODES], 2)

    def test_missing_pulse_can_hide_behind_unchanged_voltage_area(self):
        raw = trace(range(5), [0, 3, 0, 0, 0])
        baseline = audit(raw, [2])
        full = audit(raw, [2], current_dwell_threshold_a="1")
        self.assertNotIn(DWELL, baseline["full"])
        self.assertEqual(full["full"][DWELL], "4/3")
        phase = full["factors"][0]["phases"][0]
        self.assertEqual(phase["area_A_V"], "0")
        self.assertEqual((phase[DWELL], phase[DELTA]), ("0", "-4/3"))
        self.assertEqual(baseline["factors"][0]["phases"][0]["area_A_V"], phase["area_A_V"])

    def test_equal_threshold_plateau_zero_and_signed_threshold_supported(self):
        raw = trace(range(5), [-3, -2, -2, 2, -2])
        got = audit(raw, [2], current_dwell_threshold_a="-2")
        self.assertEqual(got["full"][THRESHOLD], "-2")
        self.assertEqual(got["full"][DWELL], "2")
        self.assertEqual(got["factors"][0]["phases"][0][DWELL], "0")
        flat = audit(trace(range(5), [0]*5), [2], current_dwell_threshold_a="-0")
        self.assertEqual(flat["full"][DWELL], "0")

    def test_fraction_oracle_all_signed_five_point_vectors(self):
        times = [-4, -1, 0, 4, 7]
        for threshold in ("-0.5", "0", "+.25"):
            q = Q(threshold)
            for values in product((-2, 0, 3), repeat=5):
                output = audit(trace(times, values), [2, 3],
                               current_dwell_threshold_a=threshold)
                ref = oracle(times, values, list(range(5)), q)
                self.assertEqual(Q(output["full"][DWELL]), ref)
                ref_center = oracle(times, values, list(range(5)), q, centroid=True)
                self.assertEqual(output["full"][CENTROID],
                                 str(ref_center) if ref_center is not None else None)
                ref_episodes = connected_episode_oracle(times, values, list(range(5)), q)
                self.assertEqual(output["full"][EPISODES], ref_episodes)
                ref_env = envelope_oracle(times, values, list(range(5)), q)
                self.assertEqual(output["full"][ENVELOPE], ref_env)
                for factor in output["factors"]:
                    k = factor["factor"]
                    diffs, e_diffs, c_diffs = [], [], []
                    for phase, row in enumerate(factor["phases"]):
                        indices = [0, *[j for j in range(1, 4) if j%k == phase], 4]
                        expected = oracle(times, values, indices, q)
                        center = oracle(times, values, indices, q, centroid=True)
                        self.assertEqual(row[CENTROID], str(center) if center is not None else None)
                        c_delta = (center-ref_center
                                   if center is not None and ref_center is not None else None)
                        self.assertEqual(row[C_DELTA], str(c_delta) if c_delta is not None else None)
                        if c_delta is not None:
                            c_diffs.append(c_delta)
                        self.assertEqual(Q(row[DWELL]), expected)
                        self.assertEqual(Q(row[DELTA]), expected - ref)
                        diffs.append(expected-ref)
                        want = connected_episode_oracle(times, values, indices, q)
                        self.assertEqual(row[EPISODES], want)
                        self.assertEqual(row[E_DELTA], want-ref_episodes)
                        e_diffs.append(want-ref_episodes)
                        env = envelope_oracle(times, values, indices, q)
                        self.assertEqual(row[ENVELOPE], env)
                        shifts = ({k: str(Q(env[k+"_s"]) - Q(ref_env[k+"_s"]))
                                   for k in ("infimum", "supremum")}
                                  if "infimum_s" in ref_env and "infimum_s" in env else None)
                        self.assertEqual(row[SHIFT], shifts)
                    self.assertEqual(factor[DELTA+"_range"],
                                     {"min": str(min(diffs)), "max": str(max(diffs))})
                    self.assertEqual(factor[C_DELTA+"_range"],
                                     {"min": str(min(c_diffs)), "max": str(max(c_diffs))}
                                     if c_diffs else None)
                    self.assertEqual(factor[E_DELTA+"_range"],
                                     {"min": min(e_diffs), "max": max(e_diffs)})

    def test_gates_and_rational_cap_do_not_report_partial_dwell(self):
        raw = trace(range(5), [0, 3, 0, 0, 0])
        for policy in ({"max_observed_gap_s": "1"}, {"max_omitted_current_residual_a": "1"}):
            got = audit(raw, [2], current_dwell_threshold_a="1", **policy)
            self.assertEqual(got["full"][DWELL], "4/3")
            held = got["factors"][0]["phases"][0]
            self.assertTrue(held["integral_support"].startswith("HELD_"))
            self.assertIsNone(held[DWELL])
            self.assertIsNone(held[DELTA])
            self.assertIsNone(held[CENTROID])
            self.assertIsNone(held[C_DELTA])
            self.assertIsNone(held[EPISODES])
            self.assertIsNone(held[E_DELTA])
        got = audit(raw, [2], current_dwell_threshold_a="1", max_observed_gap_s=".1")
        self.assertIsNone(got["full"][DWELL])
        self.assertIsNone(got["factors"][0][DELTA+"_range"])
        self.assertIsNone(got["full"][EPISODES])
        self.assertIsNone(got["factors"][0][E_DELTA+"_range"])
        with patch("tools.audit_trace_phase_decimation.MAX_LINEAR_ABSOLUTE_AREA_BITS", 1):
            with self.assertRaisesRegex(ValueError, "exact rational work limit"):
                audit(raw, [2], current_dwell_threshold_a="1")

    def test_cli_pins_policy_and_rejects_ambiguous_types(self):
        raw = trace(range(5), [0, 0, 0, 0, 0])
        source = Path(__file__).resolve().parents[1]/"tools/audit_trace_phase_decimation.py"
        with TemporaryDirectory() as d:
            data = Path(d)/"trace.csv"
            plan = Path(d)/"plan.json"
            data.write_bytes(raw)
            trace_pin = sha256(raw).hexdigest()
            common = [sys.executable, str(source), str(data), str(plan),
                      "--expected-trace-sha256", trace_pin, "--expected-plan-sha256"]
            good_pin = None
            for threshold in ("-1", "0", None, 0, True, "NaN", "+1/2", " 0"):
                plan.write_text(json.dumps({"trace_sha256": trace_pin, "factors": [2],
                                            THRESHOLD: threshold, WINDOW: ["0","2"]}))
                digest = sha256(plan.read_bytes()).hexdigest()
                result = subprocess.run(common+[digest], capture_output=True, text=True)
                if threshold in ("-1", "0"):
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["full"][DWELL],
                                     "4" if threshold == "-1" else "0")
                    self.assertEqual(json.loads(result.stdout)["full"][WIN]["dwell_s"],
                                     "2" if threshold == "-1" else "0")
                    if good_pin is not None:
                        bad_pin = subprocess.run(common+[good_pin], capture_output=True, text=True)
                        self.assertEqual(bad_pin.returncode, 2)
                    good_pin = digest
                else:
                    self.assertEqual((result.returncode, result.stdout), (2, ""))
