import csv
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.fit_iv_native_residual import predict_residual

ROSTER = [{"device_id": f"d{j}", "process_id": f"p{j // 2}", "features": [float(j)]}
          for j in range(6)]
BRANCHES = ["up", "down"]
VS = [-1., -.5, 0., .5, 1.]


def actual(d, b, v):
    scale = -2 if b == "up" else 3
    return scale * (1 + int(d[1:])) * (v + v ** 3)


FIT = [{"device_id": f"d{j}", "branch_id": b, "voltage_v": v,
        "residual_asinh": actual(f"d{j}", b, v)}
       for j in (0, 1, 4, 5) for b in BRANCHES for v in VS]
QUERY = [{"device_id": f"d{j}", "branch_id": b, "voltage_v": v}
         for j in (3, 2) for b in reversed(BRANCHES) for v in reversed(VS)]


def run(binary="clotho", fit=FIT, query=QUERY, **changes):
    return predict_residual(binary, fit, query, **{
        "roster": ROSTER, "branches": BRANCHES, "voltage_scale_v": 1.,
        "ridge_alpha": 1e-8, **changes,
    })


class NativeResidualTests(unittest.TestCase):
    def fake_native(self, binary, args):
        v = lambda k: Path(args[args.index(k) + 1])
        self.assertIn("--ridge-inference", args)
        p = v("--csv")
        rows = list(csv.reader(p.read_text().splitlines()))
        if args[0] == "fit":
            self.assertEqual(rows[0][-1], "residual_asinh")
            self.assertNotIn("device_id", rows[0])
            self.assertNotIn("process_id", rows[0])
            v("--out").write_text(json.dumps({
                "schema_version": "clotho.ridge_inference.v1", "model": "ridge",
                "target": "residual_asinh", "features": rows[0][:-1],
                "state": {"feature_scalers": [], "coefficients": [],
                          "intercept": 0., "target_scaler": {}},
            }))
        elif args[0] == "predict":
            self.assertFalse((p.parent / "fit.csv").exists())
            self.assertNotIn("residual_asinh", rows[0])
            self.assertTrue(v("--artifact").is_file())
            v("--out").write_text("row_index,prediction\n"
                                  + "".join(f"{i},{3*i}\n" for i in range(len(rows)-1)))
        else:
            self.fail("unexpected CLI command")

    def test_fitted_only_training_then_inference_input_order(self):
        with patch("tools.fit_iv_native_residual._invoke", side_effect=self.fake_native):
            result = run()
        self.assertEqual(result["rows"], [{**r, "residual_asinh": 3 * i}
                                          for i, r in enumerate(QUERY)])
        self.assertEqual(len(result["fitted_model_sha256"]), 64)
        self.assertGreater(result["fitted_model_bytes"], 0)

    def test_rejects_overlap_labels_duplicate_nonfinite_and_missing_branches(self):
        invalid = [
            dict(query=[{**QUERY[0], "device_id": "d4"}]),
            dict(query=[{**QUERY[0], "residual_asinh": 10}]),
            dict(query=[QUERY[0], QUERY[0]]),
            dict(query=[{**QUERY[0], "voltage_v": float("nan")}]),
            dict(query=[{**QUERY[0], "voltage_v": 1.2}]),
            dict(fit=[r for r in FIT if r["branch_id"] == "up"]),
            dict(fit=[{**FIT[0], "residual_asinh": None}]),
            dict(fit=[{**FIT[0], "current_a": 0.1}]),
            dict(roster=ROSTER + [ROSTER[0]]),
            dict(ridge_alpha=0),
        ]
        with patch("tools.fit_iv_native_residual._invoke") as native:
            for case in invalid:
                with self.subTest(case=case), self.assertRaises(ValueError):
                    run(**case)
            native.assert_not_called()

    def test_native_prediction_wrong_receipt_is_rejected(self):
        def invalid_receipt(binary, args):
            self.fake_native(binary, args)
            if args[0] == "predict":
                p = Path(args[args.index("--out") + 1])
                p.write_text(p.read_text().replace("\n1,", "\n0,"))
        with patch("tools.fit_iv_native_residual._invoke", side_effect=invalid_receipt):
            with self.assertRaisesRegex(ValueError, "ordinal or length"):
                run()

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set locally built native binary")
    def test_real_cli_matches_known_preread_branch_curvature(self):
        fit = run(binary=os.environ["CLOTHO_TEST_NATIVE"])
        self.assertLess(fit["fitted_model_bytes"], 3000)
        for expected, row in zip(QUERY, fit["rows"], strict=True):
            self.assertEqual({k: row[k] for k in expected}, expected)
            self.assertAlmostEqual(row["residual_asinh"], actual(*expected.values()), places=6)
