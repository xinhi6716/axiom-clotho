import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.predict_curve_extremum_support import decode


def payload(boxes, band=("0", "3"), extremum="max", voltage=("0", "1", "2", "3")):
    return {"extremum": extremum, "band": list(band), "branches": [
        {"branch": "SET", "voltage": list(voltage), "current": boxes}
    ]}


def branch(*args, **kwargs):
    return decode(payload(*args, **kwargs))["branches"][0]


class PeakSupport(unittest.TestCase):
    def test_exact_unique_peak(self):
        out = branch(["0", "8", "1", "0"])
        self.assertEqual(out["extremum_current_interval"], ["8", "8"])
        self.assertEqual(out["argextremum_voltage_point"], "1")

    def test_equal_peaks_do_not_hull_over_valley(self):
        out = branch(["3", "1", "3", "0"])
        self.assertEqual(out["argextremum_voltage_support"], [["0", "0"], ["2", "2"]])
        self.assertIsNone(out["argextremum_voltage_point"])

    def test_ambiguous_interval_peak_amplitude_and_location(self):
        out = branch([["0", "4"], ["1", "3"], "0", ["0", "4"]])
        self.assertEqual(out["extremum_current_interval"], ["1", "4"])
        self.assertEqual(out["argextremum_voltage_support"], [["0", "1"], ["3", "3"]])

    def test_flat_plateau_not_required_to_exist_at_box_vertices(self):
        out = branch([["0", "3"], ["1", "2"], "0", "0"])
        self.assertEqual(out["argextremum_voltage_support"], [["0", "1"]])

    def test_several_segments_merge(self):
        out = branch(["0", "0", "0", "0"])
        self.assertEqual(out["argextremum_voltage_support"], [["0", "3"]])

    def test_clipped_boundary_with_inward_rise_not_possible(self):
        out = branch([["0", "2"], "4", "1", "0"], ("1/2", "5/2"))
        self.assertEqual(out["argextremum_voltage_support"], [["1", "1"]])

    def test_clipped_boundary_cannot_raise_internal_source_past_maximum(self):
        out = branch(["2", ["0", "10"], "3", "1"], ("1/2", "5/2"))
        self.assertEqual(out["argextremum_voltage_support"], [["1", "2"]])
        # A clipped endpoint independent of the adjacent 10 A node could
        # spuriously be allowed; here inward non-rise caps it at 2 A.

    def test_exact_endpoints_of_short_band_must_respect_inward_slope(self):
        out = branch([["-1", "2"], ["-3", "-2"], ["-2", "0"]],
                     ("0", "1/4"), extremum="min", voltage=("0", "1", "2"))
        self.assertEqual(out["argextremum_voltage_support"], [["1/4", "1/4"]])
        out = branch([["-1", "2"], ["-3", "-2"], ["-2", "0"]],
                     ("3/4", "1"), voltage=("0", "1", "2"))
        self.assertEqual(out["argextremum_voltage_support"], [["3/4", "3/4"]])

    def test_interior_knot_must_respect_incident_clipped_segments(self):
        out = branch(["2", ["0", "1"], "0"], ("4/5", "6/5"),
                     voltage=("0", "1", "2"))
        self.assertEqual(out["argextremum_voltage_support"], [["4/5", "4/5"]])

    def test_interior_flat_span_must_respect_adjacent_clipped_segments(self):
        out = branch(["2", ["0", "1"], ["0", "1"], "0"], ("4/5", "3"))
        self.assertEqual(out["argextremum_voltage_support"], [["4/5", "4/5"], ["2", "2"]])

    def test_both_clipped_edges_compete_using_the_same_middle_source(self):
        # f(0.75)=0.75*y1; f(1.5)=0.5*y1+1.75. The left edge
        # would need y1 >= 7, but it can only lead inward when y1 <= 0.
        out = branch(["0", ["-10", "10"], "7/2"], ("3/4", "3/2"),
                     voltage=("0", "1", "2"))
        self.assertEqual(out["argextremum_voltage_support"], [["1", "3/2"]])

    def test_clipped_plateau_may_be_whole_band(self):
        out = branch([["0", "3"], ["1", "5"], None, None], ("1/5", "3/5"))
        self.assertEqual(out["extremum_current_interval"], ["3/5", "21/5"])
        self.assertEqual(out["argextremum_voltage_support"], [["1/5", "3/5"]])

    def test_clipped_point_requires_two_sources(self):
        self.assertEqual(branch(["1", None, "3", "4"], ("1/2", "1/2"))["reason"],
                         "MASKED_SUPPORT")

    def test_exact_point_does_not_require_neighbors(self):
        out = branch([None, ["3", "4"], None, None], ("1", "1"))
        self.assertEqual(out["extremum_current_interval"], ["3", "4"])
        self.assertEqual(out["argextremum_voltage_point"], "1")

    def test_mask_at_an_interior_knot(self):
        self.assertEqual(branch(["0", None, "2", "3"])["reason"], "MASKED_SUPPORT")

    def test_no_extrapolation(self):
        self.assertEqual(branch(["0", "1", "2", "3"], ("-1", "1"))["reason"],
                         "OUTSIDE_SCAN")

    def test_axis_direction_does_not_reverse_signed_minimum(self):
        out = branch(["1", "-2", ["-3", "-1"], "3"], extremum="min",
                     voltage=("3", "2", "1", "0"))
        self.assertEqual(out["extremum_current_interval"], ["-3", "-2"])
        self.assertEqual(out["argextremum_voltage_support"], [["1", "2"]])
        self.assertEqual(out["voltage_scan"], "DESCENDING")

    def test_source_bounds_on_exhaustive_small_integer_boxes(self):
        choices = [(0, 0), (0, 1), (1, 1), (-1, 2)]
        for box in itertools.product(choices, repeat=4):
            out = branch([list(map(str, item)) for item in box])
            maxima = [max(x) for x in itertools.product(*box)]
            self.assertEqual(out["extremum_current_interval"],
                             [str(min(maxima)), str(max(maxima))])

    def test_input_rejections(self):
        items = [
            payload(["0", "1", "2", "3"], band=("2", "1")),
            payload(["0", "1", "2", "3"], voltage=("0", "2", "1", "3")),
            payload(["0", "1", "2", "3"], voltage=("0", "1", "1", "3")),
            payload([["1", "0"], "1", "2", "3"]),
            payload([0, "1", "2", "3"]),
            payload(["nan", "1", "2", "3"]),
            payload(["0", "1", "2", "3"], extremum="absolute"),
        ]
        duplicate = payload(["0", "1", "2", "3"])
        duplicate["branches"] *= 2
        items.append(duplicate)
        for item in items:
            with self.subTest(item=item), self.assertRaises(ValueError):
                decode(item)

    def test_cli_rejects_duplicate_json_fields_and_emits_rationals(self):
        cli = Path(__file__).resolve().parents[1] / "tools/predict_curve_extremum_support.py"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "peak.json"
            source.write_text(json.dumps(payload(["0", "1", "2", "3"], ("0", "3/2"))))
            valid = subprocess.run([sys.executable, str(cli), str(source)],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(valid.stdout)["branches"][0]["argextremum_voltage_point"],
                             "3/2")
            source.write_text('{"extremum":"min","extremum":"max","band":["0","1"],"branches":[]}')
            invalid = subprocess.run([sys.executable, str(cli), str(source)],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(invalid.stdout)


if __name__ == "__main__":
    unittest.main()
