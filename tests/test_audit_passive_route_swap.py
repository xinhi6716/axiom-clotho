from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.audit_passive_route_swap import MODEL, audit, support


def make(held_ab="0.000000003", held_ba="-0.000000003"):
    def capture(name, reverse, y):
        def mark(role, route, value):
            return {"role": role, "route_id": route, "configuration_id": "edge-v1-" + route,
                    "clock_id": "epoch-1", "observed_marker_s": value}
        a, b = ("b", "a") if reverse else ("a", "b")
        return {"capture_id": name, "x": mark("x", a, 0), "y": mark("y", b, y)}

    def pair(name, ab, ba):
        return {"fixture_id": "fixture-" + name, "setup_id": "passive-setup",
                "ab": capture(name + "-ab", False, ab), "ba": capture(name + "-ba", True, ba)}

    return {"model": MODEL, "common_clock_id": "epoch-1",
            "frozen": {"capture_id": "bounds-frozen", "setup_id": "passive-setup",
                       "clock_id": "epoch-1",
                       "ab_x": {"route_id": "a", "configuration_id": "edge-v1-a"},
                       "ab_y": {"route_id": "b", "configuration_id": "edge-v1-b"},
                       "held_reference_y_minus_x_s": [0, 0],
                       "ab_residual_s": ["-0.00000000025", "0.00000000025"],
                       "ba_residual_s": ["-0.00000000025", "0.00000000025"]},
            "held": pair("held", held_ab, held_ba),
            "target": pair("target", "0.000000005", "-0.000000001")}


def with_waveform_scope(data):
    ids = [data["frozen"]["capture_id"], *(data[pair][arm]["capture_id"]
           for pair in ("held", "target") for arm in ("ab", "ba"))]
    data["waveform_scope"] = {slot: {"capture_id": capture,
                                   "x_waveform_class_sha256": "1" * 64,
                                   "y_waveform_class_sha256": "2" * 64,
                                   "marker_definition_sha256": "3" * 64,
                                   "reference_plane_sha256": "4" * 64}
                              for slot, capture in zip(
                                  ("frozen", "held_ab", "held_ba", "target_ab", "target_ba"), ids)}
    return data


class PassiveRouteSwapTest(unittest.TestCase):
    def test_stable_swap_preserves_passive_contrast(self):
        out = audit(make())
        self.assertEqual(out["target_balanced_y_minus_x_s"], "1/500000000")
        self.assertEqual(out["target_conditional_y_minus_x_s"],
                         ["7/4000000000", "9/4000000000"])
        self.assertEqual(out["target_conditional_order"], "Y_AFTER_X")

    def test_held_reference_falsifies_nonreciprocal_offset(self):
        out = audit(make(held_ba="-0.000000002"))
        self.assertEqual(out["held_y_minus_x_s"], ["1/4000000000", "3/4000000000"])
        self.assertEqual(out["holds"], ["HELD_REFERENCE_CONTRADICTS_RECIPROCITY_SUPPORT"])
        self.assertIsNone(out["target_conditional_y_minus_x_s"])
        self.assertIsNone(out["target_balanced_y_minus_x_s"])

    def test_partial_held_reference_fails_without_narrowing(self):
        data = make()
        data["frozen"]["held_reference_y_minus_x_s"] = [0, "0.0000000005"]
        out = audit(data)
        self.assertEqual(out["holds"], ["HELD_REFERENCE_ONLY_PARTIALLY_COMPATIBLE"])
        self.assertIsNone(out["target_conditional_order"])
        data["frozen"]["held_reference_y_minus_x_s"] = ["-0.00000000025", "0.00000000025"]
        self.assertEqual(audit(data)["holds"], [])

    def test_bad_assignments_fail_closed(self):
        mutations = [
            (("model",), "STOCHASTIC_SET", "explicitly declared"),
            (("target", "ab", "y", "route_id"), "a", "distinct physical routes"),
            (("target", "ba", "y", "configuration_id"), "edge-v2-a", "exact route"),
            (("target", "ba", "y", "role"), "x", "marker role"),
            (("held", "ab", "y", "clock_id"), "epoch-2", "common timebase"),
            (("target", "ba", "capture_id"), "held-ab", "distinct"),
            (("target", "setup_id"), "changed-plane", "exact setup"),
            (("target", "fixture_id"), "fixture-held", "fixture identities"),
        ]
        for path, value, error in mutations:
            with self.subTest(path=path):
                data = make()
                child = data
                for key in path[:-1]:
                    child = child[key]
                child[path[-1]] = value
                with self.assertRaisesRegex(ValueError, error):
                    audit(data)
        data = make()
        for arm, role in [("ab", "x"), ("ba", "y")]:
            data["held"][arm][role]["configuration_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "oriented route"):
            audit(data)

    def test_joint_replacement_cannot_reuse_old_frozen_scope(self):
        for field, replacement in [("setup_id", "new-setup"), ("clock_id", "new-epoch"),
                                   ("route_id", "c"), ("configuration_id", "new-edge")]:
            with self.subTest(field=field):
                data = make()
                for pair in ("held", "target"):
                    if field == "setup_id":
                        data[pair][field] = replacement
                    elif field == "clock_id":
                        data["common_clock_id"] = replacement
                        for arm, role in product(("ab", "ba"), ("x", "y")):
                            data[pair][arm][role][field] = replacement
                    else:
                        for arm, role in (("ab", "x"), ("ba", "y")):
                            data[pair][arm][role][field] = replacement
                with self.assertRaisesRegex(ValueError, "frozen residual-bound scope"):
                    audit(data)

    def test_missing_frozen_evidence_and_bad_intervals(self):
        data = make()
        del data["frozen"]["held_reference_y_minus_x_s"]
        with self.assertRaisesRegex(ValueError, "invalid fields"):
            audit(data)
        data = make()
        data["frozen"]["ab_residual_s"] = [1, -1]
        with self.assertRaisesRegex(ValueError, "reversed"):
            audit(data)

    def test_waveform_scope_is_explicit_and_strict_mode_requires_it(self):
        self.assertEqual(audit(make())["waveform_scope_status"], "NOT_VERIFIED")
        missing = audit(make(), require_waveform_scope=True)
        self.assertEqual(missing["holds"], ["WAVEFORM_SCOPE_MISSING"])
        self.assertIsNone(missing["target_conditional_y_minus_x_s"])
        exact = audit(with_waveform_scope(make()), require_waveform_scope=True)
        self.assertEqual(exact["waveform_scope_status"], "DECLARED_SCOPE_MATCH")
        self.assertEqual(exact["target_conditional_order"], "Y_AFTER_X")

    def test_waveform_mismatch_checks_roles_independently_on_every_arm(self):
        for mode, field in product(("held_ab", "held_ba", "target_ab", "target_ba"),
                                   ("x_waveform_class_sha256", "y_waveform_class_sha256",
                                    "marker_definition_sha256", "reference_plane_sha256")):
            with self.subTest(slot=mode, field=field):
                data = with_waveform_scope(make())
                data["waveform_scope"][mode][field] = "a" * 64
                out = audit(data)
                self.assertEqual(out["waveform_scope_status"], "DECLARATIONS_MISMATCH")
                self.assertEqual(out["holds"], ["WAVEFORM_SCOPE_MISMATCH"])
                self.assertIsNone(out["target_balanced_y_minus_x_s"])

    def test_waveform_scope_rejects_wrong_capture_malformed_or_partial_declarations(self):
        for which in ("wrong_capture", "bad_digest", "missing_arm"):
            with self.subTest(which=which):
                data = with_waveform_scope(make())
                scope = data["waveform_scope"]
                if which == "wrong_capture":
                    scope["target_ba"]["capture_id"] = "held-ba"
                elif which == "bad_digest":
                    scope["target_ba"]["x_waveform_class_sha256"] = "Z" * 64
                else:
                    del scope["target_ba"]
                with self.assertRaises(ValueError):
                    audit(data)

    def test_exact_enumeration_for_asymmetric_and_signed_errors(self):
        intervals = [(a, b) for a in range(-2, 3) for b in range(a, 3)]
        for a, b in product(intervals, repeat=2):
            ds = F(-7, 3), F(11, 5)
            contrast = [(ds[0] - x + ds[1] - y) / 2 for x, y in product(a, b)]
            center, bounds = support(ds, [a, b])
            self.assertEqual(bounds, (min(contrast), max(contrast)))
            self.assertEqual(center, F(-1, 15))

    def test_pinned_receipt_cli_and_hold_exit(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_passive_route_swap.py"
        for expected, data in ((0, make()), (1, make(held_ba="-0.000000002"))):
            raw = json.dumps(data).encode()
            result = subprocess.run([sys.executable, str(script), "--sha256",
                                     hashlib.sha256(raw).hexdigest()],
                                    input=raw, capture_output=True)
            self.assertEqual(result.returncode, expected, result.stderr.decode())
            self.assertIn("holds", json.loads(result.stdout))
        for expected, data in ((0, with_waveform_scope(make())), (1, make())):
            raw = json.dumps(data).encode()
            result = subprocess.run([sys.executable, str(script), "--require-waveform-scope",
                                     "--sha256", hashlib.sha256(raw).hexdigest()],
                                    input=raw, capture_output=True)
            self.assertEqual(result.returncode, expected, result.stderr.decode())
            self.assertEqual(json.loads(result.stdout)["waveform_scope_status"],
                             "NOT_VERIFIED" if expected else "DECLARED_SCOPE_MATCH")
        raw = b'{"model":0,"model":1}'
        result = subprocess.run([sys.executable, str(script), "--sha256",
                                 hashlib.sha256(raw).hexdigest()],
                                input=raw, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
