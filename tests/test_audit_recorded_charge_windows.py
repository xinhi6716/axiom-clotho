"""Exact controls for charge clipped to disjoint windows."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recorded_charge import audit as audit_whole
from tools.audit_recorded_charge_windows import audit


def receipt(rows, windows, cap):
    return {
        "ordered_time_current_samples": [[str(t), str(i)] for t, i in rows],
        "ordered_analysis_windows_s": [[str(lo), str(hi)] for lo, hi in windows],
        "max_adjacent_gap_s": str(cap),
    }


class ChargeWindowsTests(unittest.TestCase):
    def test_zero_crossing_does_not_cancel_throughput(self):
        report = audit(receipt([(0, -2), (4, 2)], [(1, 3)], 4))
        window, = report["windows"]
        self.assertTrue(report["all_windows_complete"])
        self.assertEqual(window["complete_window_charge"], {
            "signed_c": "0", "positive_c": "1/2",
            "negative_magnitude_c": "1/2", "absolute_c": "1",
        })

    def test_gap_cap_applies_before_clipping_and_no_extrapolation(self):
        report = audit(receipt([(0, 2), (1, 2), (6, 2), (7, 2)],
                               [(-2, 2), (2, 3), (6, 7), (8, 9)], 1))
        mixed, omitted, valid, outside = report["windows"]
        self.assertFalse(report["all_windows_complete"])
        self.assertEqual([mixed[k] for k in ("admitted_duration_s", "over_gap_duration_s",
                                             "outside_sample_span_duration_s")], ["1", "1", "2"])
        self.assertEqual(mixed["admitted_charge"]["signed_c"], "2")
        self.assertIsNone(mixed["complete_window_charge"])
        self.assertEqual(omitted["over_gap_duration_s"], "1")
        self.assertIsNone(omitted["admitted_charge"])
        self.assertEqual(valid["complete_window_charge"]["positive_c"], "2")
        self.assertEqual(outside["outside_sample_span_duration_s"], "1")
        self.assertIsNone(outside["admitted_charge"])

    def test_fully_admitted_zero_is_not_missing(self):
        x, = audit(receipt([(0, 0), (1, 0)], [(0, 1)], 1))["windows"]
        self.assertEqual(x["admitted_charge"], dict.fromkeys(
            ("signed_c", "positive_c", "negative_magnitude_c", "absolute_c"), "0"
        ))

    def test_whole_span_matches_existing_tool_and_touching_windows_partition(self):
        # 729 signed integer polygons including zeros and sign crossings at samples.
        times = [0, 1, 3, 4, 5, 7]
        for currents in product((-2, 0, 2), repeat=len(times)):
            rows = list(zip(times, currents))
            payload = receipt(rows, [(0, 2), (2, 6), (6, 7)], 2)
            result = audit(payload)
            baseline = audit_whole({
                "ordered_time_current_samples": payload["ordered_time_current_samples"],
            })
            self.assertTrue(result["all_windows_complete"])
            for k, baseline_k in (("signed_c", "signed_polygon_charge_c"),
                                  ("absolute_c", "absolute_polygon_charge_c"),
                                  ("positive_c", "positive_polygon_charge_c"),
                                  ("negative_magnitude_c", "negative_polygon_charge_magnitude_c")):
                total = sum(Fraction(w["complete_window_charge"][k]) for w in result["windows"])
                self.assertEqual(total, Fraction(baseline[baseline_k]), (currents, k))

    def test_reject_invalid_timeline_even_if_bad_segment_is_outside_window(self):
        with self.assertRaisesRegex(ValueError, "timestamps"):
            audit(receipt([(0, 0), (1, 0), (3, 0), (2, 0)], [(0, 1)], 1))

    def test_reject_bad_windows_and_fields(self):
        for windows in ([], [(1, 1)], [(1, 2), (0, 1)], [(0, 2), (1, 3)]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                audit(receipt([(0, 0), (1, 0)], windows, 1))
        valid = receipt([(0, 0), (1, 0)], [(0, 1)], 1)
        for key, value in (("max_adjacent_gap_s", "0"), ("max_adjacent_gap_s", 1),
                           ("ordered_time_current_samples", [["0", "NaN"], ["1", "0"]]),
                           ("ignored", None)):
            payload = deepcopy(valid)
            payload[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(payload)

    def test_cli_status_and_duplicate_key_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt"
            command = [sys.executable, "-m", "tools.audit_recorded_charge_windows", str(path)]
            payload = receipt([(0, 1), (1, 1)], [(0, 1)], 1)
            path.write_text(json.dumps(payload), encoding="utf-8")
            ok = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(json.loads(ok.stdout)["all_windows_complete"])
            payload["ordered_analysis_windows_s"] = [["0", "2"]]
            path.write_text(json.dumps(payload), encoding="utf-8")
            partial = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(partial.returncode, 1, partial.stderr)
            self.assertIsNone(json.loads(partial.stdout)["windows"][0]["complete_window_charge"])
            path.write_text(json.dumps(payload)[:-1] + ', "max_adjacent_gap_s": "4"}', encoding="utf-8")
            bad = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual((bad.returncode, bad.stdout), (2, ""))
