import copy
import csv
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from test_fit_iv_native_residual import BRANCHES, FIT, QUERY, ROSTER, run
from tools.iv_portable_native_residual import fit_native, infer_native, validate_native
from tools.iv_preread_voltage_basis import columns


OPTIONS = dict(branches=BRANCHES, voltage_scale_v=1.)
QUERY_ROSTER = [{"device_id": r["device_id"], "features": r["features"]}
                for r in ROSTER if r["device_id"] in ("d2", "d3")]


def fixture(names=None):
    names = columns(1, 3, BRANCHES) if names is None else names
    return {"schema_version": "clotho.ridge_inference.v1", "model": "ridge",
            "target": "residual_asinh", "features": names, "state": {
                "coefficients": [0.] * len(names), "intercept": 0.,
                "target_scaler": {"origin": 0., "magnitude": 1., "deviation": 1.},
                "feature_scalers": [{"origin": 0., "magnitude": 1., "deviation": 1.,
                                     "mean_delta": 0.} for _ in names]}}


class PortableNativeResidual(unittest.TestCase):
    def test_fit_and_infer_never_supply_each_others_inputs(self):
        dirs = []

        def mock(binary, args):
            d = lambda arg: Path(args[args.index(arg)+1])
            files = d("--csv").parent
            dirs.append(files)
            self.assertIn("--ridge-inference", args)
            self.assertNotIn("d2", d("--csv").read_text())
            with d("--csv").open() as f:
                header = next(csv.reader(f))
            if args[0] == "fit":
                self.assertEqual(header[-1], "residual_asinh")
                self.assertEqual(set(p.name for p in files.iterdir()), {"fit.csv"})
                d("--out").write_text(json.dumps(fixture(header[:-1])))
            else:
                self.assertEqual(args[0], "predict")
                self.assertNotIn("residual_asinh", header)
                self.assertFalse(dirs[0].exists())
                self.assertEqual(set(p.name for p in files.iterdir()), {"query.csv", "artifact.json"})
                self.assertEqual(json.loads(d("--artifact").read_text()), fixture())
                d("--out").write_text("row_index,prediction\n0,0.5\n")

        with patch("tools.iv_portable_native_residual._invoke", side_effect=mock) as native:
            state = fit_native("clotho", FIT, roster=ROSTER, ridge_alpha=1e-8, **OPTIONS)
            only = [r for r in QUERY_ROSTER if r["device_id"] == QUERY[0]["device_id"]]
            result = infer_native("clotho", state, QUERY[:1], roster=only, **OPTIONS)
        self.assertEqual(result, [{**QUERY[0], "residual_asinh": .5}])
        self.assertEqual(native.call_count, 2)
        self.assertTrue(all(not d.exists() for d in dirs))

    def test_deep_schema_error_and_unapproved_payload_rejected(self):
        base = fixture()
        validate_native(base, 1, BRANCHES)
        for key, value in [("features", base["features"][::-1]), ("target", "current_a"),
                           ("schema_version", "clotho.ridge_inference.v2"),
                           ("training_rows", []), ("model", "ols")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_native({**base, key: value}, 1, BRANCHES)
        for key, value in [("coefficients", [0.]), ("intercept", True),
                           ("target_scaler", {"origin": 0., "magnitude": 1., "deviation": 0.})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_native({**base, "state": {**base["state"], key: value}}, 1, BRANCHES)
        modified = copy.deepcopy(base)
        modified["state"]["feature_scalers"][0]["mean_delta"] = float("inf")
        with self.assertRaises(ValueError):
            validate_native(modified, 1, BRANCHES)
        modified = copy.deepcopy(base)
        modified["state"]["feature_scalers"][0]["training_feature_rows"] = [0.]
        with self.assertRaises(ValueError):
            validate_native(modified, 1, BRANCHES)

    def test_untrusted_query_features_and_labels_refused_before_command(self):
        bad = [
            [dict(QUERY[0], residual_asinh=1)],
            [dict(QUERY[0], current_a=1)],
            [QUERY[0], QUERY[0]],
            [dict(QUERY[0], voltage_v=1.2)],
            [dict(QUERY[0], device_id="not-enrolled")],
        ]
        with patch("tools.iv_portable_native_residual._invoke") as native:
            for queries in bad:
                with self.subTest(queries=queries), self.assertRaises(ValueError):
                    infer_native("clotho", fixture(), queries, roster=QUERY_ROSTER, **OPTIONS)
            with self.assertRaises(ValueError):
                infer_native("clotho", fixture(), QUERY, roster=QUERY_ROSTER+QUERY_ROSTER, **OPTIONS)
            native.assert_not_called()

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "needs locally built Rust CLI")
    def test_real_native_detached_saved_predictions_are_exact(self):
        binary = os.environ["CLOTHO_TEST_NATIVE"]
        expected = run(binary=binary)["rows"]
        state = fit_native(binary, FIT, roster=ROSTER, ridge_alpha=1e-8, **OPTIONS)
        # Real reload of the fitted artifact, not Python-side use of training inputs.
        state = json.loads(json.dumps(state, allow_nan=False))
        result = infer_native(binary, state, QUERY, roster=QUERY_ROSTER, **OPTIONS)
        self.assertEqual(expected, result)
        self.assertLess(len(json.dumps(state)), 3000)
        self.assertNotIn("process_id", json.dumps(state))
        self.assertNotIn("device_id", json.dumps(state))
