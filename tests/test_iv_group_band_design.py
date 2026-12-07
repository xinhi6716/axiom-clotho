from copy import deepcopy
from fractions import Fraction
import math
import unittest

from tools.iv_group_band_design import SCHEMA, alpha_fraction, role_devices, validate_plan


def design():
    return {
        "schema_version": SCHEMA, "model_sha256": "9" * 64,
        "alpha": "1/10", "current_scale_a": 1e-6,
        "roster": [
            {"device_id": "cal-3", "group_id": "lot-b", "role": "calibration"},
            {"device_id": "fit-1", "group_id": "lot-fit", "role": "fit"},
            {"device_id": "cal-1", "group_id": "lot-a", "role": "calibration"},
            {"device_id": "cal-2", "group_id": "lot-a", "role": "calibration"},
            {"device_id": "cal-4", "group_id": "lot-b", "role": "calibration"},
            {"device_id": "new-1", "group_id": "lot-new", "role": "target"},
            {"device_id": "new-2", "group_id": "lot-new", "role": "target"},
        ],
        "grid": [
            {"branch_id": "up", "voltage_v": .75, "modulation": 1.5},
            {"branch_id": "down", "voltage_v": -.75, "modulation": .5},
            {"branch_id": "up", "voltage_v": 0, "modulation": 1},
        ],
    }


class GroupBandDesign(unittest.TestCase):
    def test_accepts_exact_schema_and_preserves_grid_order(self):
        p = design()
        self.assertIs(validate_plan(p), p)
        self.assertEqual(p["grid"], design()["grid"])
        self.assertEqual(list(role_devices(p, "calibration")), ["cal-1", "cal-2", "cal-3", "cal-4"])
        self.assertEqual(role_devices(p, "target"), {"new-1": "lot-new", "new-2": "lot-new"})

    def test_exact_tail_frequency(self):
        self.assertEqual(alpha_fraction("1/10"), Fraction(1, 10))
        self.assertEqual(alpha_fraction("0.01"), Fraction(1, 100))
        for value in (0.1, True, "1/0", "0/9", "9/3", " 1/10", "1e-1", "0." + "1" * 19):
            with self.subTest(value=value), self.assertRaises(ValueError):
                alpha_fraction(value)

    def test_reject_model_pin_noisy_schema_and_label_fields(self):
        for fields in ({"model_sha256": "A"*64}, {"model_sha256": "1"*63}, {"answer": 3},
                       {"current_scale_a": 0}, {"current_scale_a": math.nan},
                       {"schema_version": "unknown"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_plan({**design(), **fields})
        p = design()
        p["roster"][-1]["current_a"] = 3
        with self.assertRaises(ValueError):
            validate_plan(p)

    def test_physical_identity_and_case_aliases(self):
        valid = design()
        for changes in ({"device_id":"new-1"}, {"device_id":"NEW-1"},
                        {"group_id":"LOT-A"}, {"device_id":"unknown"},
                        {"device_id":"with space"}):
            p = deepcopy(valid)
            p["roster"][-1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_plan(p)

    def test_role_partition_and_protocol_size(self):
        for changes in ({"group_id":"lot-b"}, {"role":"unknown"}, {"group_id":"lot-other"}):
            p = design()
            p["roster"][-1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_plan(p)
        p = design()
        p["roster"] = [x for x in p["roster"] if x["role"] != "fit"]
        with self.assertRaisesRegex(ValueError, "three data roles"):
            validate_plan(p)

    def test_grid_mask_controls(self):
        for fields in ({"voltage_v": -0.0}, {"voltage_v": 2**53 + 1}, {"voltage_v": -math.inf},
                       {"modulation": True}, {"modulation": 0}, {"voltage_v": "0.25"},
                       {"branch_id":"UP"}, {"current_a": 2}):
            p = design()
            p["grid"].append(dict(p["grid"][-1], voltage_v=-1) | fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_plan(p)

    def test_fit_group_can_be_different_size_and_invalid_request_raises(self):
        p = design()
        validate_plan(p)
        with self.assertRaises(ValueError):
            role_devices(p, "selection")
