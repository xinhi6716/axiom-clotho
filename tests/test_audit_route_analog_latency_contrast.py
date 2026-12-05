import copy
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools import audit_route_analog_latency_contrast as latency


def fixture():
    def calibration(route, lo, hi, obs):
        return {"route_id": route, "configuration_id": "filter-a/passive-edge",
                "frozen_capture_id": f"prior-{route}", "latency_s": [lo, hi],
                "held": {"capture_id": f"held-{route}", "observed_marker_s": obs,
                         "observed_clock_id": f"cal-clock-{route}",
                         "reference_clock_id": f"cal-clock-{route}",
                         "reference_marker_s": ["0.000020", "0.000021"]}}

    return {"model": latency.MODEL, "common_clock_id": "digital-clock",
            "measurement_capture_id": "measurement",
            "x": {"route_id": "route-X", "configuration_id": "filter-a/passive-edge",
                  "clock_id": "digital-clock", "observed_marker_s": "0.000010"},
            "y": {"route_id": "route-Y", "configuration_id": "filter-a/passive-edge",
                  "clock_id": "digital-clock", "observed_marker_s": "0.000012"},
            "calibrations": [
                calibration("route-X", 0, "0.000001", "0.000021"),
                calibration("route-Y", "0.000004", "0.000005", "0.000025")]}


class RouteLatencyContrastTest(unittest.TestCase):
    def test_order_reversal_with_identical_digital_clock(self):
        out = latency.audit(fixture())
        self.assertEqual(out["observed_order"], "Y_AFTER_X")
        self.assertEqual(out["conditional_order"], "Y_BEFORE_X")
        self.assertEqual(list(map(Fraction, out["conditional_y_minus_x_s"])),
                         [Fraction(-3, 10**6), Fraction(-1, 10**6)])

    def test_exact_same_route_cancels_once(self):
        item = fixture()
        item["y"]["route_id"] = item["x"]["route_id"]
        out = latency.audit(item)
        self.assertEqual(out["conditional_y_minus_x_s"],
                         [out["observed_y_minus_x_s"]] * 2)

    def test_match_uses_route_and_configuration(self):
        item = fixture()
        item["y"]["configuration_id"] += "/other-bandwidth"
        out = latency.audit(item)
        self.assertEqual(out["holds"], [["y", "UNMATCHED_ROUTE_CONFIGURATION"]])
        self.assertIsNone(out["conditional_y_minus_x_s"])

    def test_partial_overlap_of_held_reference_support_does_not_qualify(self):
        item = fixture()
        item["calibrations"][0]["held"]["reference_marker_s"][0] = "0.000019"
        out = latency.audit(item)
        self.assertEqual(out["holds"], [["x", "HELD_EDGE_OUTSIDE_FROZEN_SUPPORT"]])
        self.assertIsNone(out["conditional_order"])

    def test_no_cross_clock_subtraction(self):
        item = fixture()
        item["x"]["clock_id"] = "other"
        with self.assertRaisesRegex(ValueError, "digital clock"):
            latency.audit(item)

    def test_held_marker_and_reference_require_exact_shared_epoch(self):
        item = fixture()
        item["calibrations"][0]["held"]["reference_clock_id"] = "other-epoch"
        with self.assertRaisesRegex(ValueError, "held observed.*clock/epoch"):
            latency.audit(item)

    def test_no_reusing_held_capture_or_ambiguous_calibration(self):
        item = fixture()
        item["calibrations"][0]["held"]["capture_id"] = item["measurement_capture_id"]
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            latency.audit(item)
        item = fixture()
        item["calibrations"].append(copy.deepcopy(item["calibrations"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            latency.audit(item)

    def test_cross_zero_is_unresolved_against_enumerated_delay_corners(self):
        for xlo, ylo, dx, dy in itertools.product(range(3), repeat=4):
            item = fixture()
            for c, lo, width in zip(item["calibrations"], (xlo, ylo), (dx, dy)):
                c["latency_s"] = [lo, lo + width]
                c["held"].update(observed_marker_s=20 + lo, reference_marker_s=[20, 20])
            item["x"]["observed_marker_s"], item["y"]["observed_marker_s"] = 10, 12
            out = latency.audit(item)
            brute = [(12 - b) - (10 - a)
                     for a, b in itertools.product((xlo, xlo + dx), (ylo, ylo + dy))]
            self.assertEqual(list(map(Fraction, out["conditional_y_minus_x_s"])),
                             [min(brute), max(brute)])
        self.assertEqual(latency.sign(0, 2), "UNRESOLVED")
        self.assertEqual(latency.sign(-2, 0), "UNRESOLVED")

    @staticmethod
    def witnessed(item):
        def declaration(capture):
            return {"capture_id": capture, "reference_event_id": "split-passive-edge",
                    "evidence_sha256": "a" * 64}
        for role in ("x", "y"):
            item[role]["reference_event"] = declaration(item["measurement_capture_id"])
        for cal in item["calibrations"]:
            held = cal["held"]
            for entry in ("observed_reference_event", "reference_reference_event"):
                held[entry] = declaration(held["capture_id"])
        return item

    def test_shared_clock_does_not_admit_cross_trigger_sign_flip(self):
        item = self.witnessed(fixture())
        item["y"]["route_id"] = item["x"]["route_id"]
        item["x"]["observed_marker_s"], item["y"]["observed_marker_s"] = 10, "10.125"
        out = latency.audit(item, require_reference_event=True)
        self.assertEqual(out["conditional_y_minus_x_s"], ["1/8", "1/8"])
        self.assertEqual(out["measurement_reference_event"], "DECLARED_MATCH")
        item["y"]["observed_marker_s"] = "9.125"
        item["y"]["reference_event"]["capture_id"] = "second-trigger"
        self.assertEqual(Fraction(item["y"]["observed_marker_s"]) - 10, Fraction(-7, 8))
        out = latency.audit(item)
        self.assertEqual(out["holds"], [["measurement", "REFERENCE_EVENT_CONTRADICTED"]])
        self.assertIsNone(out["observed_y_minus_x_s"])
        self.assertIsNone(out["conditional_order"])

    def test_same_capture_id_does_not_override_different_edge_or_evidence(self):
        for field, value in (("reference_event_id", "second-edge"), ("evidence_sha256", "b" * 64)):
            with self.subTest(field=field):
                item = self.witnessed(fixture())
                item["y"]["reference_event"][field] = value
                self.assertEqual(latency.audit(item)["measurement_reference_event"], "CONTRADICTED")
                item = self.witnessed(fixture())
                item["calibrations"][0]["held"]["reference_reference_event"][field] = value
                out = latency.audit(item, require_reference_event=True)
                self.assertEqual(out["holds"], [["x", "HELD_REFERENCE_EVENT_CONTRADICTED"]])
                self.assertIsNone(out["conditional_y_minus_x_s"])

    def test_legacy_unknown_reported_and_strict_holds(self):
        item = fixture()
        legacy = latency.audit(item)
        self.assertEqual(legacy["measurement_reference_event"], "NOT_VERIFIED")
        self.assertEqual(legacy["held_reference_events"], {"x": "NOT_VERIFIED", "y": "NOT_VERIFIED"})
        self.assertIsNotNone(legacy["conditional_y_minus_x_s"])
        strict = latency.audit(item, require_reference_event=True)
        self.assertEqual(strict["holds"], [["measurement", "REFERENCE_EVENT_NOT_VERIFIED"],
                                           ["x", "HELD_REFERENCE_EVENT_NOT_VERIFIED"],
                                           ["y", "HELD_REFERENCE_EVENT_NOT_VERIFIED"]])
        self.assertIsNone(strict["conditional_y_minus_x_s"])
        item = self.witnessed(item)
        del item["y"]["reference_event"]
        item["x"]["reference_event"]["capture_id"] = "not-measurement"
        self.assertEqual(latency.audit(item)["measurement_reference_event"], "CONTRADICTED")

    def test_malformed_reference_event_is_invalid_not_legacy(self):
        item = self.witnessed(fixture())
        item["x"]["reference_event"]["evidence_sha256"] = 7
        with self.assertRaisesRegex(ValueError, "evidence SHA-256"):
            latency.audit(item)

    def test_cli_checks_pinned_bytes_and_duplicate_json(self):
        script = Path(latency.__file__)
        raw = json.dumps(fixture()).encode("utf-8")

        def invoke(data, digest, *flags):
            return subprocess.run([sys.executable, str(script), "--sha256", digest, *flags],
                                  input=data, capture_output=True, check=False)

        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(invoke(raw, digest).returncode, 0)
        strict = invoke(raw, digest, "--require-reference-event")
        self.assertEqual(strict.returncode, 1)
        self.assertIsNone(json.loads(strict.stdout)["conditional_order"])
        self.assertEqual(invoke(raw + b" ", digest).returncode, 2)
        duplicate = b'{"model": 1, "model": 2}'
        failure = invoke(duplicate, hashlib.sha256(duplicate).hexdigest())
        self.assertEqual(failure.returncode, 2)
        self.assertIn(b"duplicate JSON field", failure.stderr)


if __name__ == "__main__":
    unittest.main()
