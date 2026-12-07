from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools.iv_portable_hybrid_bundle import (
    build_bundle, bundle_bytes, load_bundle, read_bundle, validate_bundle, write_bundle,
)


def parts():
    return dict(
        backbone={"feature_count": 2, "grid": [
            {"branch": "up", "voltage": "1/5"}, {"branch": "down", "voltage": "-2/5"}]},
        certificate={"grid": [
            {"branch": "up", "voltage": .2}, {"branch": "down", "voltage": -.4}],
            "cells": [[[-1, 1], [0, 2]]], "eligible": [[True, False]]},
        residual={"model": "stub"},
        current_scale_a=1e-6, voltage_scale_v=1., shrinkage=.5, cap_asinh=1.,
    )


class TestHybridBundle(unittest.TestCase):
    def setUp(self):
        self.backbone_check = Mock()
        self.cert_check = Mock()
        self.native_check = Mock()
        connector = patch("tools.iv_portable_hybrid_bundle._validators",
                          return_value=(self.backbone_check, self.cert_check, self.native_check))
        self.addCleanup(connector.stop)
        connector.start()

    def test_order_and_feature_width_bound_child_validation(self):
        p = parts()
        bundle = build_bundle(**p)
        self.backbone_check.assert_called_once_with(p["backbone"])
        self.cert_check.assert_called_once_with(p["certificate"])
        self.native_check.assert_called_once_with(p["residual"], 2, ["up", "down"])
        self.assertEqual(load_bundle(bundle_bytes(bundle)), bundle)
        # Member ordering does not affect the emitted bytes.
        self.assertEqual(bundle_bytes(dict(reversed(list(bundle.items())))), bundle_bytes(bundle))

    def test_child_validation_is_not_swallowed(self):
        self.native_check.side_effect = ValueError("invalid native fitted state")
        with self.assertRaisesRegex(ValueError, "invalid native"):
            build_bundle(**parts())

    def test_grid_order_voltage_and_cell_shape_must_match(self):
        good = build_bundle(**parts())
        cases = [
            lambda b: b["certificate"]["grid"].reverse(),
            lambda b: b["certificate"]["grid"][1].update(voltage=-.2),
            lambda b: b["backbone"]["grid"][0].update(
                voltage="20000000000000001/100000000000000000"),
            lambda b: b["certificate"]["cells"][0].pop(),
            lambda b: b.update(voltage_scale_v=.3),
            lambda b: b.update(training_rows=[]),
        ]
        for change in cases:
            wrong = deepcopy(good)
            change(wrong)
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_bundle(wrong)

    def test_policy_and_correction_support(self):
        for change in ({"shrinkage": 0}, {"residual": None}, {"cap_asinh": 0},
                       {"current_scale_a": float("nan")}, {"shrinkage": 1.01},
                       {"voltage_scale_v": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_bundle(**{**parts(), **change})
        p = parts()
        p["certificate"]["eligible"] = [[False, False]]
        with self.assertRaisesRegex(ValueError, "support"):
            build_bundle(**p)
        p.update(shrinkage=0, residual=None, cap_asinh=0)
        self.assertIsNone(build_bundle(**p)["residual"])

    def test_read_rejects_unknown_fields_duplicate_keys_and_unbounded_bytes(self):
        raw = bundle_bytes(build_bundle(**parts()))
        for data in (b"", b" " * 2_000_001, raw.replace(b'"stub"', b'NaN'),
                     raw.replace(b'"model":', b'"model":1,"model":'),
                     raw.replace(b'"current_scale_a":', b'"observed":[],"current_scale_a":')):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                load_bundle(data)

    def test_atomic_immutable_destination_and_pinned_read(self):
        good = build_bundle(**parts())
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d, "bundle.json")
            pin = write_bundle(dest, good)
            self.assertEqual(pin, sha256(dest.read_bytes()).hexdigest())
            self.assertEqual(read_bundle(dest, pin), good)
            with self.assertRaises(FileExistsError):
                write_bundle(dest, good)
            self.assertEqual(list(Path(d).iterdir()), [dest])
            with self.assertRaises(ValueError):
                read_bundle(dest, "0" * 64)
            linked = Path(d, "dangling.json")
            linked.symlink_to(Path(d, "nonexistent"))
            with self.assertRaises(FileExistsError):
                write_bundle(linked, good)
            self.assertTrue(linked.is_symlink())
