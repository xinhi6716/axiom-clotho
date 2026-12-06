from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_wgfmu_calibrated_terminal_pair as app


ROOT=Path(__file__).resolve().parents[1]


def packed(ob):
    b=json.dumps(ob,sort_keys=True,separators=(",",":")).encode()
    return b,sha256(b).hexdigest()


def fixture():
    config="a"*64
    p={"model":app.MODEL,"configuration_sha256":config,
       "landmark_plan":{"prior_offset_s":["-1","1"],"drive_support_s":["0","10"],
                        "reference_support_s":["0","10"],"landmark_ids":["a","b"]},
       "aperture_a_s":["2","4"],"aperture_b_s":["6","8"],"max_adjacent_gap_s":"10",
       "path_drop_v":["0","0"],"target_a_v":["9/10","11/10"],"target_b_v":["9/10","11/10"],
       "max_abs_contrast_v":"0"}
    c={"configuration_sha256":config,"calibration_capture_sha256":"b"*64,"landmarks":[
        {"landmark_id":"a","drive_time_s":["1","3"],"reference_time_s":["2","2"]},
        {"landmark_id":"b","drive_time_s":["7","9"],"reference_time_s":["8","8"]}]}
    t={"configuration_sha256":config,"measurement_capture_sha256":"c"*64,
       "drive_samples":[["0","1"],["10","2"]],"reference_samples":[["0","0"],["10","1"]]}
    return p,c,t


def run(p,c,t):
    return app.audit(*packed(p),*packed(c),*packed(t))


class TestDeskewPair(unittest.TestCase):
    def test_inter_aperture_gap_is_separately_observed_without_averaging(self):
        p, c, t = fixture()
        p["landmark_plan"]["prior_offset_s"] = [0, 0]
        t["reference_samples"] = [[0, 0], [10, 0]]
        t["drive_samples"] = [[0, 1], [4, 1], [5, 3], [6, 1], [10, 1]]
        p["pointwise_terminal_voltage_limits"] = {
            "aperture_a_v": [1, 1], "aperture_b_v": [1, 1]}
        self.assertEqual(run(p, c, t)["status"], "PASS")
        p["pointwise_terminal_voltage_limits"]["inter_aperture_gap_v"] = [0, 2]
        out = run(p, c, t)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["level_a_v"], ["1", "1"])
        self.assertEqual(out["level_b_v"], ["1", "1"])
        self.assertEqual(out["pointwise_terminal_voltage"]["inter_aperture_gap"], {
            "enclosure_v": ["1", "3"], "target_v": ["0", "2"], "status": "HOLD",
            "witness_drive_time_s": ["4", "5"], "witness_offset_s": ["0", "0"]})
        p["pointwise_terminal_voltage_limits"]["inter_aperture_gap_v"][1] = 3
        self.assertEqual(run(p, c, t)["status"], "PASS")

    def test_gap_requires_continuous_support_and_bounded_gap_path_drop(self):
        p, c, t = fixture()
        p["landmark_plan"]["prior_offset_s"] = [0, 0]
        p["max_adjacent_gap_s"] = "1"
        t["drive_samples"] = [[2, 1], [3, 1], [4, 1], [6, 1], [7, 1], [8, 1]]
        t["reference_samples"] = [[i, 0] for i in range(11)]
        p["pointwise_terminal_voltage_limits"] = {
            "aperture_a_v": [1, 1], "aperture_b_v": [1, 1]}
        self.assertEqual(run(p, c, t)["status"], "PASS")
        p["pointwise_terminal_voltage_limits"]["inter_aperture_gap_v"] = [0, 2]
        out = run(p, c, t)
        self.assertEqual((out["status"], out["reason"]),
                         ("HOLD", "INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT"))
        p["max_adjacent_gap_s"] = 2
        self.assertEqual(run(p, c, t)["status"], "PASS")
        p["aperture_b_s"] = [4, 8]
        with self.assertRaisesRegex(ValueError, "separated apertures"):
            run(p, c, t)
        p["aperture_b_s"] = [6, 8]
        p["model"] = app.DIFFERENTIAL_MODEL
        p["path_drop_change_b_minus_a_v"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "constant drop"):
            run(p, c, t)

    def test_missing_gap_does_not_erase_known_aperture_failures(self):
        p, c, t = fixture()
        p["landmark_plan"]["prior_offset_s"] = [0, 0]
        p["max_adjacent_gap_s"] = 1
        t["drive_samples"] = [[2, 1], [3, 1], [4, 1], [6, 1], [7, 1], [8, 1]]
        t["reference_samples"] = [[i, 0] for i in range(11)]
        p["pointwise_terminal_voltage_limits"] = {
            "aperture_a_v": [1, 1], "aperture_b_v": [2, 3],
            "inter_aperture_gap_v": [0, 2]}
        out = run(p, c, t)
        self.assertEqual((out["status"], out["reason"]),
                         ("FAIL", "INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT"))
        peaks = out["pointwise_terminal_voltage"]
        self.assertEqual(peaks["aperture_a"]["status"], "PASS")
        self.assertEqual(peaks["aperture_b"]["status"], "FAIL")
        self.assertEqual(peaks["inter_aperture_gap"], {
            "status": "HOLD", "target_v": ["0", "2"],
            "reason": "INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT", "missing_arms": ["drive"]})
        self.assertEqual(out["level_b_v"], ["1", "1"])
        p["pointwise_terminal_voltage_limits"]["aperture_b_v"] = [1, 1]
        p["target_a_v"] = [2, 3]
        out = run(p, c, t)
        self.assertEqual(out["status"], "FAIL")
        self.assertEqual(out["checks"]["level_a"], "FAIL")
        p["target_a_v"] = [1, 1]
        t["reference_samples"] = [[i, 0] for i in (2, 3, 4, 6, 7, 8)]
        out = run(p, c, t)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["pointwise_terminal_voltage"]["inter_aperture_gap"]["missing_arms"],
                         ["drive", "reference"])

    def test_separately_identified_signed_passive_challenges_gate_transfer(self):
        p,c,t = fixture()
        ref = "d"*64
        p["passive_reference"] = {"reference_sha256":ref,
                                  "target_current_a":["-2","-1"], "target_voltage_v":["-4","-3"]}
        c["passive_reference"] = {"reference_sha256":ref, "observation_sha256":"e"*64,
                                  "current_a":["-2","-1"], "voltage_v":["-4","-3"]}
        t["passive_reference"] = {**c["passive_reference"], "observation_sha256":"f"*64}
        self.assertEqual(run(p,c,t)["status"], "PASS")  # inclusive at both endpoints
        for field, interval, expected in (("current_a",[1,2],"FAIL"),
                                          ("current_a",[-3,-1],"HOLD"),
                                          ("voltage_v",[-5,-4],"HOLD")):
            with self.subTest(field=field, interval=interval):
                bad = {**t, "passive_reference": {**t["passive_reference"],field:interval}}
                result = run(p,c,bad)
                self.assertEqual((result["status"], result["reason"]),
                                 ("HOLD", "PASSIVE_REFERENCE_NOT_CERTIFIED"))
                self.assertEqual(result["passive_reference"]["captures"]["trace"]["checks"][field],
                                 expected)
                self.assertNotIn("clock", result)
                self.assertNotIn("contrast_b_minus_a_v", result)

    def test_frozen_passive_conditioning_rejects_unmatched_observation_setup(self):
        from itertools import product

        plan, cal, trace = fixture()
        reference = "d" * 64
        conditions = {
            role: dict(zip(app.PASSIVE_CONDITION_FIELDS, [code * 64 for code in codes]))
            for role, codes in (("calibration", "123"), ("trace", "456"))
        }
        plan["passive_reference"] = {
            "reference_sha256": reference, "target_current_a": [-2, -1], "target_voltage_v": [1, 2],
            "observation_roster": {
                "calibration": {"capture_sha256": cal["calibration_capture_sha256"],
                                "observation_sha256": "e" * 64},
                "trace": {"capture_sha256": trace["measurement_capture_sha256"],
                          "observation_sha256": "f" * 64},
            },
            "observation_conditioning": conditions,
        }
        rows = (("calibration", cal, "e"), ("trace", trace, "f"))
        for defects in product((False, True), repeat=6):
            for i, (role, parent, code) in enumerate(rows):
                parent["passive_reference"] = {
                    "reference_sha256": reference, "observation_sha256": code * 64,
                    "current_a": [-2, -1], "voltage_v": [1, 2],
                    "conditioning": {
                        field: ("0" * 64 if defects[3*i+j] else value)
                        for j, (field, value) in enumerate(conditions[role].items())
                    },
                }
            report = run(plan, cal, trace)
            self.assertEqual(report["status"], "HOLD" if any(defects) else "PASS")
            for i, (role, _, _) in enumerate(rows):
                capture = report["passive_reference"]["captures"][role]
                self.assertEqual(capture["conditioning_mismatches"], [
                    field for field, changed in zip(app.PASSIVE_CONDITION_FIELDS, defects[3*i:3*i+3])
                    if changed
                ])
                self.assertEqual(set(capture["checks"].values()), {"PASS"})
            if any(defects):
                self.assertEqual(report["reason"], "PASSIVE_REFERENCE_NOT_CERTIFIED")
                self.assertNotIn("clock", report)
        original = trace["passive_reference"].pop("conditioning")
        with self.assertRaisesRegex(ValueError, "invalid fields"):
            run(plan, cal, trace)
        trace["passive_reference"]["conditioning"] = original
        del plan["passive_reference"]["observation_roster"]
        with self.assertRaisesRegex(ValueError, "requires a frozen roster"):
            run(plan, cal, trace)

    def test_passive_difference_gates_whole_signed_cartesian_enclosure(self):
        p,c,t = fixture()
        ref = "d"*64
        p["passive_reference"] = {"reference_sha256":ref, "target_current_a":[-4,-1],
                                  "target_voltage_v":[3,6]}
        c["passive_reference"] = {"reference_sha256":ref, "observation_sha256":"e"*64,
                                  "current_a":[-4,-3], "voltage_v":[3,4]}
        t["passive_reference"] = {"reference_sha256":ref, "observation_sha256":"f"*64,
                                  "current_a":[-3,-2], "voltage_v":[4,5]}
        old = run(p,c,t)
        self.assertEqual(old["status"], "PASS")
        self.assertNotIn("trace_minus_calibration", old["passive_reference"])
        d = p["passive_reference"]
        d.update(target_trace_minus_calibration_current_a=[0,2],
                 target_trace_minus_calibration_voltage_v=[0,2])
        out = run(p,c,t)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["passive_reference"]["trace_minus_calibration"]["current_a"],
                         {"enclosure":["0","2"],"target":["0","2"],"status":"PASS"})
        for band,status in ((["1/2","3/2"],"HOLD"), ([-2,-1],"FAIL")):
            with self.subTest(band=band):
                d["target_trace_minus_calibration_voltage_v"] = band
                held = run(p,c,t)
                self.assertEqual((held["status"],held["reason"]),
                                 ("HOLD","PASSIVE_REFERENCE_NOT_CERTIFIED"))
                self.assertNotIn("clock", held)
                self.assertNotIn("level_a_v", held)
                self.assertEqual(held["passive_reference"]["captures"]["trace"]["checks"]["voltage_v"],
                                 "PASS")
                self.assertEqual(held["passive_reference"]["trace_minus_calibration"]["voltage_v"]["status"],
                                 status)
        del d["target_trace_minus_calibration_voltage_v"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)

    def test_passive_challenge_checks_wrong_identity_missing_and_recycled_source(self):
        p,c,t = fixture()
        ref = "d"*64
        p["passive_reference"] = {"reference_sha256":ref, "target_current_a":[1,2],
                                  "target_voltage_v":[3,4]}
        c["passive_reference"] = {"reference_sha256":ref, "observation_sha256":"e"*64,
                                  "current_a":[1,2], "voltage_v":[3,4]}
        with self.assertRaisesRegex(ValueError, "invalid fields"):
            run(p,c,t)
        for field, bad_value, field_in_result in (
                ("reference_sha256","f"*64,"reference_matches"),
                ("observation_sha256","e"*64,"distinct_observation"),
                ("observation_sha256",t["measurement_capture_sha256"],"distinct_observation")):
            with self.subTest(field=field, bad_value=bad_value):
                t["passive_reference"] = {**c["passive_reference"],"observation_sha256":"f"*64,
                                          field:bad_value}
                out = run(p,c,t)
                self.assertEqual(out["status"],"HOLD")
                self.assertFalse(out["passive_reference"]["captures"]["trace"][field_in_result])
                self.assertNotIn("level_a_v", out)

    def test_frozen_passive_roster_gates_substitution_even_with_valid_bands(self):
        p, c, t = fixture()
        ref, ca, tr = "d"*64, "e"*64, "f"*64
        p["passive_reference"] = {"reference_sha256": ref, "target_current_a": [-2, -1],
                                  "target_voltage_v": [1, 2]}
        c["passive_reference"] = {"reference_sha256": ref, "observation_sha256": ca,
                                  "current_a": [-2, -1], "voltage_v": [1, 2]}
        t["passive_reference"] = {**c["passive_reference"], "observation_sha256": tr}

        def run_checks(expected_c, expected_t):
            p["passive_reference"]["observation_roster"] = {
                "calibration": {"capture_sha256": expected_c, "observation_sha256": ca},
                "trace": {"capture_sha256": expected_t, "observation_sha256": tr},
            }
            return run(p, c, t)

        parent_c, parent_t = c["calibration_capture_sha256"], t["measurement_capture_sha256"]
        self.assertEqual(run_checks(parent_c, parent_t)["passive_reference"]["status"], "PASS")
        swapped_parent = run_checks(parent_t, parent_c)
        self.assertEqual(swapped_parent["status"], "HOLD")
        self.assertFalse(swapped_parent["passive_reference"]["captures"]["calibration"]
                         ["frozen_capture_matches"])
        self.assertNotIn("clock", swapped_parent)
        c["passive_reference"]["observation_sha256"] = tr
        t["passive_reference"]["observation_sha256"] = ca
        swap = run_checks(parent_c, parent_t)
        self.assertEqual(swap["reason"], "PASSIVE_REFERENCE_NOT_CERTIFIED")
        self.assertTrue(swap["passive_reference"]["captures"]["trace"]["distinct_observation"])
        self.assertFalse(swap["passive_reference"]["captures"]["trace"]
                         ["frozen_observation_matches"])
        self.assertNotIn("clock", swap)
        with self.assertRaisesRegex(ValueError, "four distinct"):
            run_checks(parent_c, parent_c)
        del p["passive_reference"]["observation_roster"]
        self.assertEqual(run(p,c,t)["passive_reference"]["status"], "PASS")

    def test_passive_timing_requires_entire_signed_change_on_transfer_clock(self):
        p, c, t = fixture()
        ref, ca, tr, epoch = (char * 64 for char in "def9")
        p["calibration_transfer"] = {"clock_epoch_sha256": epoch, "max_calibration_age_s": 20}
        p["passive_reference"] = {
            "reference_sha256": ref, "target_current_a": [-2, -1], "target_voltage_v": [1, 2],
            "observation_roster": {
                "calibration": {"capture_sha256": c["calibration_capture_sha256"], "observation_sha256": ca},
                "trace": {"capture_sha256": t["measurement_capture_sha256"], "observation_sha256": tr},
            },
            "observation_timing": {"calibration_capture_minus_observation_s": [0, 3],
                                   "trace_capture_minus_observation_s": [-3, 0]},
        }

        def stamp(lo, hi):
            return {"clock_epoch_sha256": epoch, "enclosure_s": [lo, hi]}

        c["capture_time"], t["capture_time"] = stamp(100, 101), stamp(111, 112)
        for row, obs, interval in ((c, ca, (98, 100)), (t, tr, (112, 114))):
            row["passive_reference"] = {"reference_sha256": ref, "observation_sha256": obs,
                                        "current_a": [-2, -1], "voltage_v": [1, 2],
                                        "observation_time": stamp(*interval)}
        out = run(p, c, t)
        self.assertEqual(out["passive_reference"]["status"], "PASS")
        self.assertEqual(out["passive_reference"]["captures"]["trace"]
                         ["capture_minus_observation_s"]["enclosure"], ["-3", "0"])
        for interval, expected in [((111, 114), "HOLD"), ((90, 95), "FAIL"), ((116, 117), "FAIL")]:
            with self.subTest(interval=interval):
                t["passive_reference"]["observation_time"] = stamp(*interval)
                out = run(p, c, t)
                self.assertEqual(out["reason"], "PASSIVE_REFERENCE_NOT_CERTIFIED")
                self.assertEqual(out["passive_reference"]["captures"]["trace"]
                                 ["capture_minus_observation_s"]["status"], expected)
                self.assertNotIn("clock", out)
        t["passive_reference"]["observation_time"]["clock_epoch_sha256"] = "8"*64
        with self.assertRaisesRegex(ValueError, "different transfer clock epoch"):
            run(p, c, t)
        del p["passive_reference"]["observation_roster"]
        with self.assertRaisesRegex(ValueError, "requires a frozen roster and transfer clock"):
            run(p, c, t)

    def test_passive_pair_timing_checks_observations_not_only_parent_captures(self):
        p, c, t = fixture()
        ref, ca, tr, epoch = (ch * 64 for ch in "def9")
        p["calibration_transfer"] = {"clock_epoch_sha256": epoch, "max_calibration_age_s": 30}
        timing = {"calibration_capture_minus_observation_s": [-15, 15],
                  "trace_capture_minus_observation_s": [-15, 15],
                  "trace_minus_calibration_observation_s": [1, 20]}
        p["passive_reference"] = {
            "reference_sha256": ref, "target_current_a": [-2, -1], "target_voltage_v": [1, 2],
            "observation_roster": {
                "calibration": {"capture_sha256": c["calibration_capture_sha256"], "observation_sha256": ca},
                "trace": {"capture_sha256": t["measurement_capture_sha256"], "observation_sha256": tr},
            },
            "observation_timing": timing,
        }

        def stamp(lo, hi):
            return {"clock_epoch_sha256": epoch, "enclosure_s": [lo, hi]}

        c["capture_time"], t["capture_time"] = stamp(100, 101), stamp(111, 112)
        for row, obs, interval in ((c, ca, (106, 108)), (t, tr, (109, 112))):
            row["passive_reference"] = {"reference_sha256": ref, "observation_sha256": obs,
                                        "current_a": [-2, -1], "voltage_v": [1, 2],
                                        "observation_time": stamp(*interval)}
        out = run(p, c, t)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual(out["passive_reference"]["trace_minus_calibration_observation_s"]
                         ["enclosure"], ["1", "6"])
        for interval, pair_status in [((107, 110), "HOLD"), ((103, 104), "FAIL")]:
            with self.subTest(interval=interval):
                t["passive_reference"]["observation_time"] = stamp(*interval)
                out = run(p, c, t)
                passive = out["passive_reference"]
                self.assertEqual(out["reason"], "PASSIVE_REFERENCE_NOT_CERTIFIED")
                self.assertNotIn("clock", out)
                self.assertTrue(all(row["capture_minus_observation_s"]["status"] == "PASS"
                                    for row in passive["captures"].values()))
                self.assertEqual(passive["trace_minus_calibration_observation_s"]["status"], pair_status)
        del timing["trace_minus_calibration_observation_s"]
        self.assertEqual(run(p, c, t)["passive_reference"]["status"], "PASS")

    def test_common_offset_cancels_contrast_not_absolute(self):
        p,c,t=fixture()
        out=run(p,c,t)
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["clock"]["common_offset_s"],["-1","1"])
        self.assertEqual(out["level_a_v"],["9/10","11/10"])
        self.assertEqual(out["level_b_v"],["9/10","11/10"])
        self.assertEqual(out["contrast_b_minus_a_v"],["0","0"])
        p["target_a_v"]=["19/20","21/20"]
        out=run(p,c,t)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["checks"]["contrast"],"PASS")

    def test_pointwise_gate_detects_cancelling_excursions_with_matching_means(self):
        plan, cal, trace = fixture()
        trace["drive_samples"] = [[0,1],[2,1],["5/2",3],[3,1],["7/2",-1],[4,1],[10,1]]
        trace["reference_samples"] = [[0,0],[10,0]]
        ordinary = run(plan, cal, trace)
        self.assertEqual(ordinary["status"], "PASS")
        self.assertEqual(ordinary["level_a_v"], ["1","1"])
        self.assertEqual(ordinary["contrast_b_minus_a_v"], ["0","0"])
        self.assertNotIn("pointwise_terminal_voltage", ordinary)

        bounds = {"aperture_a_v":[0,2], "aperture_b_v":[1,1]}
        plan["pointwise_terminal_voltage_limits"] = bounds
        held = run(plan, cal, trace)
        self.assertEqual(held["status"], "HOLD")
        self.assertEqual(held["checks"], ordinary["checks"])
        peaks = held["pointwise_terminal_voltage"]
        self.assertEqual(peaks["aperture_a"]["enclosure_v"], ["-1","3"])
        self.assertEqual(peaks["aperture_a"]["witness_drive_time_s"], ["7/2","5/2"])
        self.assertEqual(peaks["aperture_b"]["status"], "PASS")
        bounds["aperture_a_v"] = [-1,3]
        self.assertEqual(run(plan, cal, trace)["status"], "PASS")
        bounds["aperture_b_v"] = [2,3]
        self.assertEqual(run(plan, cal, trace)["status"], "FAIL")
        bounds["aperture_b_v"] = [3,2]
        with self.assertRaisesRegex(ValueError, "reversed interval"):
            run(plan, cal, trace)

    def test_fixed_time_certificate_distinguishes_certain_and_possible_excursions(self):
        p, c, t = fixture()
        t["reference_samples"] = [[0, 0], [10, 0]]
        t["drive_samples"] = [[0, 1], [4, 1], [5, 3], [6, 1], [10, 1]]
        limits = p["pointwise_terminal_voltage_limits"] = {
            "aperture_a_v": [0, 2], "aperture_b_v": [0, 2],
            "inter_aperture_gap_v": [0, 2]}
        self.assertEqual(run(p, c, t)["status"], "HOLD")
        limits["certify_fixed_time_failures"] = True
        out = run(p, c, t)
        self.assertEqual(out["status"], "FAIL")
        gap = out["pointwise_terminal_voltage"]["inter_aperture_gap"]
        self.assertEqual(gap["fixed_time_failure"],
                         {"drive_time_s": "5", "enclosure_v": ["3", "3"]})
        # A single fixed witness must remain disjoint across full closed
        # uncertainty, not simply exceed the band at a favorite offset.
        p["path_drop_v"] = [0, 1]
        p["target_a_v"] = p["target_b_v"] = [0, 2]
        out = run(p, c, t)
        self.assertEqual(out["status"], "HOLD")
        self.assertNotIn("fixed_time_failure",
                         out["pointwise_terminal_voltage"]["inter_aperture_gap"])
        limits["certify_fixed_time_failures"] = 1
        with self.assertRaisesRegex(ValueError, "opt-in must be true"):
            run(p, c, t)

    def test_fixed_time_failure_uses_reference_knots_not_only_offset_endpoints(self):
        from tools.audit_wgfmu_boxcar_terminal_mean import _Trace
        from fractions import Fraction as F
        drive = _Trace([F(0), F(4)], [F(4), F(4)])
        ref = _Trace([F(0), F(2), F(4)], [F(0), F(2), F(0)])
        # At both extreme shifts corrected V=4, but interior shift gives 2.
        self.assertIsNone(app._fixed_time_failure(
            drive, ref, [F(2)], (F(-2), F(2)), (0, 0), (0, 0), (0, 2)))
        self.assertEqual(app._fixed_time_failure(
            drive, ref, [F(2)], (F(-2), F(2)), (0, 0), (0, 0), (0, 1)),
            {"drive_time_s": "2", "enclosure_v": ["2", "4"]})

    def test_pointwise_strip_solver_matches_exhaustive_cell_vertices(self):
        from fractions import Fraction as F
        from itertools import product

        xt = list(map(F, [0,2,4,5]))
        yt = list(map(F, [-2,1,3,6]))
        aperture = F(1,2),F(9,2)
        for offset, sv, rv in product(((F(-1),F(1)), (F(0),F(0)), (F(-1,2),F(1))),
                                      product((-2,0,3),repeat=4), product((-1,2),repeat=4)):
            drive = app.mean._Trace(xt, tuple(map(F,sv)))
            ref = app.mean._Trace(yt, tuple(map(F,rv)))
            lo,hi = offset
            a,b = aperture
            xs = [a,*[x for x in xt if a < x < b],b]
            corners = {(x,y) for x,y in product(xs,yt) if lo <= x-y <= hi}
            corners.update((x,x-d) for x,d in product(xs,offset))
            corners.update((y+d,y) for y,d in product(yt,offset) if a <= y+d <= b)
            vals = [drive.value(x)-ref.value(y) for x,y in corners]
            lower,upper = app._pointwise_extrema(drive,ref,aperture,offset)
            self.assertEqual((lower[0],upper[0]), (min(vals),max(vals)))
            for value,x,shift in (lower,upper):
                self.assertTrue(a <= x <= b and lo <= shift <= hi)
                self.assertEqual(value,drive.value(x)-ref.value(x-shift))

    def test_same_path_drop_widens_absolute_only(self):
        p,c,t=fixture()
        p["path_drop_v"]=["0","1/50"]
        out=run(p,c,t)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["level_a_v"],["22/25","11/10"])
        self.assertEqual(out["contrast_b_minus_a_v"],["0","0"])

    def test_differential_drop_can_defeat_apparent_equal_window_pass(self):
        p,c,t=fixture()
        self.assertEqual(run(p,c,t)["status"],"PASS")
        p["model"]=app.DIFFERENTIAL_MODEL
        p["path_drop_v"]=["-1/40","1/40"]
        p["path_drop_change_b_minus_a_v"]=["1/50","1/25"]
        out=run(p,c,t)
        self.assertEqual(out["status"],"FAIL")
        self.assertEqual(out["checks"]["contrast"],"FAIL")
        self.assertEqual(out["level_a_v"],["7/8","9/8"])
        self.assertEqual(out["level_b_v"],["167/200","221/200"])
        self.assertEqual(out["contrast_b_minus_a_v"],["-1/25","-1/50"])
        del p["path_drop_change_b_minus_a_v"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)

    def test_common_model_cannot_silently_ignore_declared_differential_bound(self):
        p,c,t=fixture()
        p["path_drop_change_b_minus_a_v"]=["1/50","1/25"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)
        p["model"]=app.DIFFERENTIAL_MODEL
        p["path_drop_change_b_minus_a_v"]=["1/25","1/50"]
        with self.assertRaisesRegex(ValueError,"reversed"):
            run(p,c,t)

    def test_offset_evidence_must_be_common_and_keep_full_support(self):
        p,c,t=fixture()
        c["landmarks"][0]["drive_time_s"]=["3","3"]
        c["landmarks"][1]["drive_time_s"]=["7","7"]
        out=run(p,c,t)
        self.assertEqual(out["reason"],"NO_COMMON_LANDMARK_TRANSLATION")
        self.assertNotIn("level_a_v",out)
        p,c,t=fixture()
        p["aperture_a_s"]=["0","2"]
        out=run(p,c,t)
        self.assertEqual(out["reason"],"INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT")
        self.assertNotIn("contrast_b_minus_a_v",out)

    def test_detect_measured_contrast_and_do_not_borrow_config(self):
        p,c,t=fixture()
        t["drive_samples"]=[["0","1"],["10","3"]]
        out=run(p,c,t)
        self.assertEqual(out["status"],"FAIL")
        self.assertEqual(out["contrast_b_minus_a_v"],["2/5","2/5"])
        t["configuration_sha256"]="f"*64
        with self.assertRaises(ValueError):
            run(p,c,t)
        p,c,t=fixture()
        t["measurement_capture_sha256"]=c["calibration_capture_sha256"]
        with self.assertRaises(ValueError):
            run(p,c,t)

    def test_frozen_age_window_requires_all_capture_times_to_be_compatible(self):
        p,c,t=fixture()
        epoch="e"*64
        p["calibration_transfer"]={"clock_epoch_sha256":epoch,"max_calibration_age_s":"5"}
        c["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":["100","102"]}
        t["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":["102","105"]}
        out=run(p,c,t)
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["calibration_transfer"]["age_s"],["0","5"])
        for observed,age in [
            (["101","105"],["-1","5"]),      # overlapping uncertainty
            (["102","105.1"],["0","51/10"]), # max exceeds lifetime
            (["98","99"],["-4","-1"]),       # reversed acquisition
            (["108","110"],["6","10"]),      # stale despite matching configuration
        ]:
            with self.subTest(observed=observed):
                t["capture_time"]["enclosure_s"]=observed
                out=run(p,c,t)
                self.assertEqual(out["status"],"HOLD")
                self.assertEqual(out["reason"],"CALIBRATION_TRANSFER_AGE_NOT_CERTIFIED")
                self.assertEqual(out["calibration_transfer"]["age_s"],age)
                self.assertNotIn("checks",out)

    def test_strict_transfer_cannot_use_unpinned_or_mismatched_capture_time(self):
        p,c,t=fixture()
        epoch="e"*64
        stamp={"clock_epoch_sha256":epoch,"enclosure_s":["0","0"]}
        p["calibration_transfer"]={"clock_epoch_sha256":epoch,"max_calibration_age_s":"5"}
        c["capture_time"]=dict(stamp)
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)
        t["capture_time"]={**stamp,"clock_epoch_sha256":"f"*64}
        with self.assertRaisesRegex(ValueError,"transfer clock epoch"):
            run(p,c,t)
        t["capture_time"]=dict(stamp)
        p["calibration_transfer"]["max_calibration_age_s"]="0"
        with self.assertRaisesRegex(ValueError,"lifetime must be positive"):
            run(p,c,t)
        del p["calibration_transfer"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)

    def test_frozen_route_binds_roles_and_fixture_before_any_voltage_result(self):
        p,c,t=fixture()
        self.assertNotIn("voltage_route",run(p,c,t))
        route = dict(zip(app.ROUTE_FIELDS, (n*64 for n in "def")))
        for source in (p,c,t):
            source["voltage_route"] = dict(route)
        out = run(p,c,t)
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["voltage_route"]["expected"],route)
        # Even with a matching generic configuration and unchanged waveform,
        # exchanging subtraction roles invalidates the evidence transfer.
        swapped = {**route, "drive_path_sha256":route["reference_path_sha256"],
                   "reference_path_sha256":route["drive_path_sha256"]}
        t["voltage_route"] = swapped
        out = run(p,c,t)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["reason"],"FROZEN_VOLTAGE_ROUTE_MISMATCH")
        self.assertEqual(out["voltage_route"]["mismatched_fields"],
                         {"calibration":[], "trace":["drive_path_sha256","reference_path_sha256"]})
        self.assertFalse({"level_a_v", "clock", "contrast_b_minus_a_v", "checks"} & out.keys())
        # Calibration and trace agreeing with each other on a replacement
        # fixture is insufficient if both disagree with the frozen plan.
        c["voltage_route"] = {**route, "fixture_sha256":"8"*64}
        t["voltage_route"] = dict(c["voltage_route"])
        out = run(p,c,t)
        self.assertEqual(out["voltage_route"]["mismatched_fields"],
                         {"calibration":["fixture_sha256"], "trace":["fixture_sha256"]})

    def test_voltage_route_must_be_complete_and_cannot_replace_age_gate(self):
        p,c,t=fixture()
        route = dict(zip(app.ROUTE_FIELDS, (n*64 for n in "def")))
        p["voltage_route"] = dict(route)
        c["voltage_route"] = dict(route)
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)
        t["voltage_route"] = {**route, "reference_path_sha256":route["drive_path_sha256"]}
        with self.assertRaisesRegex(ValueError,"distinct drive and reference"):
            run(p,c,t)
        t["voltage_route"] = {**route, "reference_path_sha256":"x"*64}
        with self.assertRaisesRegex(ValueError,"lowercase SHA-256"):
            run(p,c,t)
        t["voltage_route"] = dict(route)
        epoch="2"*64
        p["calibration_transfer"]={"clock_epoch_sha256":epoch,"max_calibration_age_s":"5"}
        c["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":["100","102"]}
        t["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":["102","105"]}
        self.assertEqual(run(p,c,t)["status"],"PASS")
        t["capture_time"]["enclosure_s"]=["103","106"]
        out = run(p,c,t)
        self.assertEqual(out["reason"],"CALIBRATION_TRANSFER_AGE_NOT_CERTIFIED")
        self.assertEqual(out["voltage_route"]["status"],"PASS")
        self.assertNotIn("checks",out)
        del p["voltage_route"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)

    def test_frozen_regime_holds_despite_equal_route_and_valid_age(self):
        p,c,t=fixture()
        route = dict(zip(app.ROUTE_FIELDS, (n*64 for n in "def")))
        regime = dict(zip(app.REGIME_FIELDS, (n*64 for n in "123")))
        for row in (p,c,t):
            row["voltage_route"]=dict(route)
        epoch = "4"*64
        p["calibration_transfer"]={"clock_epoch_sha256":epoch,"max_calibration_age_s":5}
        c["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":[100,102]}
        t["capture_time"]={"clock_epoch_sha256":epoch,"enclosure_s":[102,105]}
        legacy=run(p,c,t)
        self.assertEqual(legacy["status"],"PASS")
        self.assertNotIn("calibration_regime",legacy)
        for row in (p,c,t):
            row["calibration_regime"]=dict(regime)
        good=run(p,c,t)
        self.assertEqual(good["status"],"PASS")
        self.assertEqual(good["contrast_b_minus_a_v"],legacy["contrast_b_minus_a_v"])
        self.assertEqual(good["calibration_regime"]["expected"],regime)
        for field in app.REGIME_FIELDS:
            with self.subTest(field=field):
                t["calibration_regime"]={**regime,field:"5"*64}
                out=run(p,c,t)
                self.assertEqual(out["status"],"HOLD")
                self.assertEqual(out["reason"],"FROZEN_CALIBRATION_REGIME_MISMATCH")
                self.assertEqual(out["voltage_route"]["status"],"PASS")
                self.assertEqual(out["calibration_regime"]["mismatched_fields"],
                                 {"calibration":[],"trace":[field]})
                self.assertFalse({"clock","level_a_v","contrast_b_minus_a_v","checks"} & out.keys())
        c["calibration_regime"]=dict(t["calibration_regime"])
        out=run(p,c,t)
        self.assertEqual(out["calibration_regime"]["mismatched_fields"],
                         {"calibration":["stimulus_chronology_sha256"],
                          "trace":["stimulus_chronology_sha256"]})

    def test_regime_binding_rejects_missing_or_malformed_receipt_descriptors(self):
        p,c,t=fixture()
        regime=dict(zip(app.REGIME_FIELDS, (n*64 for n in "123")))
        p["calibration_regime"]=dict(regime)
        c["calibration_regime"]=dict(regime)
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)
        t["calibration_regime"]={**regime,"load_state_sha256":"x"*64}
        with self.assertRaisesRegex(ValueError,"lowercase SHA-256"):
            run(p,c,t)
        t["calibration_regime"]=dict(regime)
        del c["calibration_regime"]["range_state_sha256"]
        with self.assertRaisesRegex(ValueError,"invalid fields"):
            run(p,c,t)

    def test_cli_three_receipts_are_independent_and_pinned(self):
        packed_files=[packed(x) for x in fixture()]
        with TemporaryDirectory() as d:
            paths=[Path(d)/x for x in ("plan","calibration","trace")]
            cmd=[sys.executable,str(ROOT/"tools/audit_wgfmu_calibrated_terminal_pair.py"),
                 *map(str,paths)]
            for name,path,(data,digest) in zip(("plan","calibration","trace"),paths,packed_files):
                path.write_bytes(data)
                cmd.extend(["--expected-"+name+"-sha256",digest])
            good=subprocess.run(cmd,check=False,capture_output=True,text=True)
            self.assertEqual(good.returncode,0,good.stdout)
            for path,(data,_) in zip(paths,packed_files):
                path.write_bytes(data+b" ")
                bad=subprocess.run(cmd,check=False,capture_output=True,text=True)
                path.write_bytes(data)
                self.assertEqual(bad.returncode,2,bad.stdout)
                self.assertEqual(json.loads(bad.stdout)["status"],"HOLD")
