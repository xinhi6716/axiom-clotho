import copy
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_saved_ridge_semantic_equivalence as audit
from tools.predict_curve_from_saved_ridge import FORMAT, predict_saved


def fixture():
    return {
        "format": FORMAT,
        "features": [{"name": "y", "scale": "5/2"}, {"name": "x", "scale": "3"}],
        "grid": [{"branch": "out", "voltage": "1"}, {"branch": "back", "voltage": "-1/2"}],
        "weights": [{"intercept": "2", "coefficients": ["4", "5"]}, None],
    }


class SavedRidgeEquivalenceTests(unittest.TestCase):
    def test_compensated_reorder(self):
        a = fixture()
        b = {
            "format": FORMAT,
            "features": [{"name": "x", "scale": "6"}, {"name": "y", "scale": "5/4"}],
            "grid": a["grid"][::-1],
            "weights": [None, {"intercept": "2", "coefficients": ["10", "2"]}],
        }
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
        self.assertFalse(r["same_feature_order"])
        self.assertFalse(r["same_grid_order"])
        self.assertEqual(r["differing_coordinates"], [])
        self.assertIsNone(r["witness"])
        for x, y in itertools.product(range(-2, 3), repeat=2):
            qa = {"features": ["y", "x"], "rows": [{"device_id": "q", "x": [y, x]}]}
            qb = {"features": ["x", "y"], "rows": [{"device_id": "q", "x": [x, y]}]}
            self.assertEqual(predict_saved(a, qa)["curves"][0]["curve"],
                             predict_saved(b, qb)["curves"][0]["curve"][::-1])

    def test_slope_witness_uses_first_different_axis_in_name_order(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"] = ["6", "9"]
        w = audit.compare(a, b)["witness"]
        self.assertEqual(w, {"coordinate": {"branch": "out", "voltage": "1"},
                             "x_by_feature": {"x": 1, "y": 0}, "left": "11/3", "right": "5",
                             "left_replay": "REPLAY_CONFIRMED", "right_replay": "REPLAY_CONFIRMED"})

    def test_mask_change_is_not_zero_and_precedes_intercept_by_coordinate(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"] = [{"intercept": "0", "coefficients": ["0", "0"]},
                        {"intercept": "0", "coefficients": ["0", "0"]}]
        r = audit.compare(a, b)
        self.assertEqual([c["branch"] for c in r["differing_coordinates"]], ["back", "out"])
        self.assertIsNone(r["witness"]["left"])
        self.assertEqual(r["witness"]["right"], "0")
        self.assertEqual(r["witness"]["x_by_feature"], {"x": 0, "y": 0})

    def test_intercept_difference_has_zero_witness(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["intercept"] = "-3/2"
        w = audit.compare(a, b)["witness"]
        self.assertEqual((w["left"], w["right"]), ("2", "-3/2"))
        self.assertEqual(w["x_by_feature"], {"x": 0, "y": 0})

    def test_feature_and_coordinate_mismatch_has_no_affine_witness(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["features"][0]["name"] = "z"
        b["grid"][0]["voltage"] = "2"
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "SCHEMA_MISMATCH")
        self.assertEqual(r["left_only_features"], ["y"])
        self.assertEqual(r["right_only_features"], ["z"])
        self.assertEqual(r["left_only_coordinates"], [{"branch": "out", "voltage": "1"}])
        self.assertIsNone(r["witness"])

    def test_distinguishes_math_from_runtime_budget(self):
        a = fixture()
        a["features"][1]["scale"] = "1/" + str(2**1800)
        a["weights"][0]["coefficients"][1] = str(2**1800)
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"][1] = "0"
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "AFFINE_MAP_DIFFERENT")
        self.assertEqual(r["witness"]["left"], str(2**3600 + 2))
        self.assertEqual(r["witness"]["left_replay"], "PREDICTOR_ARITHMETIC_LIMIT")
        self.assertEqual(r["witness"]["right_replay"], "REPLAY_CONFIRMED")

    def test_equivalent_maps_do_not_promise_same_intermediate_budget(self):
        big = str(2**2047)
        a = {"format": FORMAT, "features": [{"name": n, "scale": "1"} for n in "xyz"],
             "grid": [{"branch": "out", "voltage": "1"}],
             "weights": [{"intercept": "0", "coefficients": [big, big, "-" + big]}]}
        b = copy.deepcopy(a)
        b["features"] = [b["features"][i] for i in (0, 2, 1)]
        b["weights"][0]["coefficients"] = [big, "-" + big, big]
        self.assertEqual(audit.compare(a, b)["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
        query = {"features": list("xyz"), "rows": [{"device_id": "q", "x": [1, 1, 1]}]}
        with self.assertRaisesRegex(ValueError, "arithmetic budget"):
            predict_saved(a, query)
        query["features"] = list("xzy")
        self.assertEqual(predict_saved(b, query)["curves"][0]["curve"], [big])

    def test_finite_runtime_distinguishes_equivalent_maps_and_both_blocked(self):
        big = str(2**2047)
        a = {"format": FORMAT, "features": [{"name": n, "scale": "1"} for n in "xyz"],
             "grid": [{"branch": "out", "voltage": "1"}],
             "weights": [{"intercept": "0", "coefficients": [big, big, "-" + big]}]}
        b = copy.deepcopy(a)
        b["features"] = [b["features"][i] for i in (0, 2, 1)]
        b["weights"][0]["coefficients"] = [big, "-" + big, big]
        query = {"features": list("zyx"), "rows": [{"device_id": "q", "x": [1, 1, 1]}]}
        math = audit.compare(a, b)
        self.assertEqual(math["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
        self.assertEqual(audit.compare_runtime(a, b, math, query), {
            "status": "ASYMMETRIC_RUNTIME_LIMIT", "rows": 1, "differing_cells": None,
            "left": "PREDICTOR_ARITHMETIC_LIMIT", "right": "REPLAY_CONFIRMED",
        })
        blocked = audit.compare_runtime(a, a, audit.compare(a, a), query)
        self.assertEqual(blocked["status"], "HOLD_BOTH_RUNTIME_LIMIT")
        self.assertIsNone(blocked["differing_cells"])
        query["rows"].append({"device_id": "invalid-later", "x": [None, 1, 1]})
        with self.assertRaisesRegex(ValueError, "bounded exact query"):
            audit.compare_runtime(a, a, audit.compare(a, a), query)

    def test_runtime_batch_normalizes_grid_order_and_compares_only_submitted_points(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["grid"].reverse()
        b["weights"].reverse()
        b["weights"][1]["coefficients"][1] = "6"
        query = {"features": ["x", "y"], "rows": [
            {"device_id": "z", "x": [0, 5]}, {"device_id": "a", "x": [0, 2]},
        ]}
        math = audit.compare(a, b)
        self.assertEqual(math["status"], "AFFINE_MAP_DIFFERENT")
        equal_here = audit.compare_runtime(a, b, math, query)
        self.assertEqual((equal_here["status"], equal_here["differing_cells"]),
                         ("MATCH_ON_PINNED_BATCH", 0))
        query["rows"][0]["x"][0] = 1
        different_here = audit.compare_runtime(a, b, math, query)
        self.assertEqual((different_here["status"], different_here["differing_cells"]),
                         ("DIFFERENT_ON_PINNED_BATCH", 1))
        b["grid"][1]["voltage"] = "2"
        hold = audit.compare_runtime(a, b, audit.compare(a, b), query)
        self.assertEqual(hold["status"], "HOLD_NO_COMMON_ARTIFACT_SCHEMA")
        self.assertIsNone(hold["differing_cells"])

    def test_finite_runtime_requires_deployable_receipt_not_just_affine_values(self):
        big = str(2**2047)
        a = {"format": FORMAT, "features": [{"name": "x", "scale": "1"}],
             "grid": [{"branch": "out", "voltage": str(i)} for i in range(48)],
             "weights": [{"intercept": big, "coefficients": ["0"]} for _ in range(48)]}
        q = {"features": ["x"], "rows": [
            {"device_id": f"q{i}", "x": [0]} for i in range(170)]}
        # Exact arithmetic succeeds at every cell; its deployed receipt does not.
        self.assertEqual(len(predict_saved(a, q)["curves"]), 170)
        limit = "PREDICTOR_RECEIPT_BYTE_LIMIT"
        both = audit.compare_runtime(a, a, audit.compare(a, a), q)
        self.assertEqual((both["status"], both["left"], both["right"], both["differing_cells"]),
                         ("HOLD_BOTH_RUNTIME_LIMIT", limit, limit, None))
        b = copy.deepcopy(a)
        for row in b["weights"]:
            row["intercept"] = "0"
        one = audit.compare_runtime(a, b, audit.compare(a, b), q)
        self.assertEqual((one["status"], one["left"], one["right"], one["differing_cells"]),
                         ("ASYMMETRIC_RUNTIME_LIMIT", limit, "REPLAY_CONFIRMED", None))
        # A smaller batch still yields deployable matching results.
        q["rows"] = q["rows"][:2]
        small = audit.compare_runtime(a, a, audit.compare(a, a), q)
        self.assertEqual((small["status"], small["differing_cells"]), ("MATCH_ON_PINNED_BATCH", 0))

    def test_runtime_batch_enforces_cell_budget_and_shared_schema(self):
        a = fixture()
        a["grid"] = [{"branch": "out", "voltage": str(i)} for i in range(512)]
        a["weights"] = [None] * 512
        queries = {"features": ["y", "x"], "rows": [
            {"device_id": f"r{i}", "x": [0, 0]} for i in range(17)]}
        result = audit.compare(a, a)
        with self.assertRaisesRegex(ValueError, "cell budget"):
            audit.compare_runtime(a, a, result, queries)
        queries["rows"].pop()
        self.assertEqual(audit.compare_runtime(a, a, result, queries)["differing_cells"], 0)
        queries["features"][1] = "missing"
        with self.assertRaisesRegex(ValueError, "feature set"):
            audit.compare_runtime(a, a, result, queries)

    def test_runtime_opt_in_requires_pin_and_emits_no_raw_identifiers(self):
        with tempfile.TemporaryDirectory() as path:
            left, right, queries = [Path(path) / p for p in ("left", "right", "queries")]
            for f in (left, right):
                f.write_text(json.dumps(fixture()), encoding="utf-8")
            queries.write_text(json.dumps({"features": ["y", "x"], "rows": [
                {"device_id": "do-not-copy", "x": [1, 2]}]}), encoding="utf-8")
            ld, rd, qd = (sha256(f.read_bytes()).hexdigest() for f in (left, right, queries))
            argv = [sys.executable, str(Path(audit.__file__)), str(left), str(right),
                    "--expected-left-sha256", ld, "--expected-right-sha256", rd]
            def run(*args):
                return subprocess.run(argv + list(args), capture_output=True, text=True)
            baseline = run()
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            self.assertNotIn("runtime_batch", json.loads(baseline.stdout))
            missing = run("--runtime-queries", str(queries))
            self.assertEqual((missing.returncode, missing.stdout), (2, ""))
            invalid = run("--runtime-queries", str(queries),
                          "--expected-runtime-queries-sha256", "1" * 64)
            self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
            valid = run("--runtime-queries", str(queries), "--expected-runtime-queries-sha256", qd)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertNotIn("do-not-copy", valid.stdout)
            self.assertEqual(json.loads(valid.stdout)["runtime_batch"]["queries_sha256"], qd)

    def test_identical_pinned_query_file_against_actual_deployed_cli(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["features"].reverse()
        b["weights"][0]["coefficients"].reverse()
        with tempfile.TemporaryDirectory() as path:
            def write(name, data):
                f = Path(path) / name
                f.write_text(json.dumps(data), encoding="utf-8")
                return str(f), sha256(f.read_bytes()).hexdigest()

            left, ld = write("left", a)
            right, rd = write("right", b)
            q = {"features": ["y", "x"], "rows": [{"device_id": "private-id", "x": [1, 2]}]}
            queries, qd = write("queries", q)

            def run(*args):
                return subprocess.run([sys.executable, *args], capture_output=True, text=True)

            def deployed(path, digest):
                return run(str(Path(audit.__file__).with_name("predict_curve_from_saved_ridge.py")),
                           "predict", path, queries, "--expected-artifact-sha256", digest,
                           "--expected-queries-sha256", qd)

            def audited(right, rd, *flags, pinned=True):
                query_args = ["--runtime-queries", queries,
                              "--expected-runtime-queries-sha256", qd] if pinned else []
                return run(str(Path(audit.__file__)), left, right,
                           "--expected-left-sha256", ld, "--expected-right-sha256", rd,
                           *query_args, *flags)

            strict = "--require-identical-query-input"
            confirmed = deployed(left, ld)
            self.assertEqual(confirmed.returncode, 0, confirmed.stderr)
            self.assertEqual(json.loads(confirmed.stdout)["queries_sha256"], qd)
            rejected = deployed(right, rd)
            self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
            self.assertIn("query feature order or identity", rejected.stderr)
            loose = audited(right, rd)
            self.assertEqual(loose.returncode, 0, loose.stderr)
            self.assertEqual(json.loads(loose.stdout)["runtime_batch"]["status"], "MATCH_ON_PINNED_BATCH")
            different = audited(right, rd, strict)
            self.assertEqual(different.returncode, 0, different.stderr)
            self.assertNotIn("private-id", different.stdout)
            self.assertEqual(json.loads(different.stdout)["runtime_batch"], {
                "status": "ASYMMETRIC_IDENTICAL_QUERY_INPUT_REJECTED", "rows": 1,
                "differing_cells": None, "left": "REPLAY_CONFIRMED",
                "right": "PREDICTOR_QUERY_FEATURE_ORDER_OR_IDENTITY_MISMATCH",
                "queries_sha256": qd, "query_input_mode": "IDENTICAL_PINNED_FILE_NO_REORDER",
            })
            matching = json.loads(audited(left, ld, strict).stdout)["runtime_batch"]
            self.assertEqual((matching["status"], matching["differing_cells"]),
                             ("MATCH_ON_PINNED_BATCH", 0))
            self.assertEqual(audited(left, ld, strict, pinned=False).returncode, 2)
            q["features"] = ["not-x", "y"]
            queries, qd = write("queries", q)
            self.assertEqual(deployed(left, ld).returncode, 2)
            self.assertEqual(deployed(right, rd).returncode, 2)
            both = json.loads(audited(right, rd, strict).stdout)["runtime_batch"]
            self.assertEqual(both["status"], "HOLD_BOTH_IDENTICAL_QUERY_INPUT_REJECTED")
            self.assertIsNone(both["differing_cells"])

    def test_strict_artifact_validation(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"][0] = "4/1"
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            audit.compare(a, b)

    def test_real_cli_requires_byte_pins_and_rejects_duplicate_fields(self):
        tool = Path(audit.__file__)
        with tempfile.TemporaryDirectory() as path:
            l, r = Path(path) / "l.json", Path(path) / "r.json"
            l.write_bytes(json.dumps(fixture()).encode())
            r.write_bytes(b"\n" + l.read_bytes())
            dl, dr = (sha256(p.read_bytes()).hexdigest() for p in (l, r))

            def run(rd):
                return subprocess.run([sys.executable, str(tool), str(l), str(r),
                                       "--expected-left-sha256", dl, "--expected-right-sha256", rd],
                                      capture_output=True, text=True)

            good = run(dr)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["right_sha256"], dr)
            self.assertEqual(json.loads(good.stdout)["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
            bad = run(dl)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256 mismatch", bad.stderr)
            r.write_bytes(b'{"format":"fake",' + l.read_bytes()[1:])
            bad = run(sha256(r.read_bytes()).hexdigest())
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate", bad.stderr)
