from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.build_predictive_iv_folds import (
    MAX_ROSTER_BYTES, build_folds, freeze_roster,
)


def row(i, p, features=None):
    return {"device_id": i, "process_id": p,
            "features": [0.0, -2] if features is None else features}


class PredictiveIVFolds(unittest.TestCase):
    def setUp(self):
        self.roster = [row("d4", "x"), row("d3", "x"),
                       row("d1", "m"), row("d2", "z")]

    def test_process_folds_exclude_all_devices_of_the_held_process(self):
        self.assertEqual(build_folds(self.roster, "process"), [
            {"fold_id": "process:m", "train_device_ids": ["d2", "d3", "d4"],
             "test_device_ids": ["d1"]},
            {"fold_id": "process:x", "train_device_ids": ["d1", "d2"],
             "test_device_ids": ["d3", "d4"]},
            {"fold_id": "process:z", "train_device_ids": ["d1", "d3", "d4"],
             "test_device_ids": ["d2"]},
        ])

    def test_device_holdout_allows_sibling_in_training_but_never_same_device(self):
        folds = build_folds(self.roster, "device")
        self.assertEqual([x["fold_id"] for x in folds],
                         ["device:d1", "device:d2", "device:d3", "device:d4"])
        self.assertEqual(folds[2]["train_device_ids"], ["d1", "d2", "d4"])
        self.assertEqual(folds[2]["test_device_ids"], ["d3"])

    def test_every_enrollment_is_tested_once_regardless_of_input_order(self):
        for axis in ("process", "device"):
            expected = build_folds(self.roster, axis)
            for roster in permutations(self.roster):
                folds = build_folds(list(roster), axis)
                self.assertEqual(expected, folds)
                tests = Counter(d for f in folds for d in f["test_device_ids"])
                ids = {r["device_id"] for r in roster}
                self.assertEqual(dict(tests), dict.fromkeys(ids, 1))
                for f in folds:
                    a, b = set(f["train_device_ids"]), set(f["test_device_ids"])
                    self.assertTrue(a)
                    self.assertTrue(b)
                    self.assertEqual(a | b, ids)
                    self.assertFalse(a & b)

    def test_values_are_not_used_to_select_folds_or_exposed_in_manifest(self):
        changed = [dict(r, features=[999, float(i)]) for i, r in enumerate(self.roster)]
        self.assertEqual(build_folds(self.roster, "process"), build_folds(changed, "process"))

    def test_rejects_repeated_identity_even_if_claimed_process_differs(self):
        for label in ("x", "new"):
            with self.assertRaisesRegex(ValueError, "repeated device_id"):
                build_folds(self.roster + [row("d4", label)], "process")

    def test_rejects_outcome_keys_and_bad_identifiers(self):
        for bad in (
            dict(row("new", "x"), current_a=8),
            dict(row("new", "x"), sweep={"v": [0]}),
            row(" d1", "x"), row("d1 ", "x"), row("new", "UNKnoWN"),
            row("new", ""), row("new", "p\n"), row("d" * 81, "p"),
            row(7, "p"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_folds(self.roster + [bad], "process")

    def test_rejects_invalid_numeric_and_feature_dimension(self):
        for features in ([0, True], [0, "1"], [0, None], [float("nan"), 0],
                         [0, float("inf")], [0, 10**501], [0], [0] * 65, []):
            with self.subTest(features=features), self.assertRaises(ValueError):
                build_folds(self.roster + [row("new", "x", features)], "device")

    def test_rejects_a_single_held_process_or_unsupported_axis_or_roster(self):
        with self.assertRaisesRegex(ValueError, "two distinct groups"):
            build_folds([row("d1", "x"), row("d2", "x")], "process")
        for roster, axis in (([], "device"), ({}, "process"),
                             (self.roster, "sweep")):
            with self.assertRaises(ValueError):
                build_folds(roster, axis)

    def test_membership_budget_is_enforced_before_generating_folds(self):
        many = [row(f"d{i}", "a" if i & 1 else "b") for i in range(513)]
        with self.assertRaisesRegex(ValueError, "membership budget"):
            build_folds(many, "device")
        self.assertEqual(len(build_folds(many, "process")), 2)

    def test_cli_uses_exact_bytes_and_does_not_override_existing_output(self):
        tool = Path(__file__).resolve().parents[1] / "tools" / "build_predictive_iv_folds.py"
        with TemporaryDirectory() as dirname:
            src, dest = Path(dirname) / "roster.json", Path(dirname) / "folds.json"
            raw = json.dumps(self.roster).encode("utf-8")
            src.write_bytes(raw)
            pin = sha256(raw).hexdigest()
            args = [sys.executable, str(tool), "--roster", str(src), "--axis",
                    "process", "--roster-sha256", pin]
            def invoke(*extra):
                return subprocess.run(args + list(extra), capture_output=True, check=False)
            good = invoke()
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout),
                             {"schema": "clotho.predictive_iv_folds.v1", "axis": "process",
                              "roster_sha256": pin, "folds": build_folds(self.roster, "process")})
            self.assertEqual(invoke("--output", str(dest)).returncode, 0)
            self.assertEqual(dest.read_bytes(), good.stdout)
            self.assertEqual(invoke("--output", str(dest)).returncode, 2)
            self.assertEqual(dest.read_bytes(), good.stdout)
            src.write_bytes(raw + b"\n")
            result = invoke()
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", result.stderr)
            self.assertEqual(result.stdout, b"")

    def test_pinned_duplicate_keys_nonjson_constants_and_oversize_fails(self):
        duplicate = (b'[{"device_id":"a","device_id":"b",'
                     b'"process_id":"x","features":[1]}]')
        nonjson = b'[{"device_id":"a","process_id":"x","features":[NaN]}]'
        with TemporaryDirectory() as dirname:
            src = Path(dirname) / "roster.json"
            for raw, message in ((duplicate, "duplicate JSON key"),
                                 (nonjson, "not a JSON number"),
                                 (b" " * (MAX_ROSTER_BYTES + 1), "input budget")):
                src.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, message):
                    freeze_roster(src, sha256(raw).hexdigest(), "device")


if __name__ == "__main__":
    unittest.main()
