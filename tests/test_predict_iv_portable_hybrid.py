import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools.predict_iv_portable_hybrid import main, predict_hybrid


GRID = [{"branch": "up", "voltage": "1/3"}, {"branch": "down", "voltage": "-1"}]
BUNDLE = {
    "backbone": {"grid": GRID, "feature_count": 1},
    "certificate": {"saved": "cert"},
    "residual": {"saved": "native"},
    "voltage_scale_v": 1.0, "current_scale_a": 1.0, "shrinkage": 0.5, "cap_asinh": 0.125,
}
QUERY = {"rows": [{"device_id": "dev-Z", "features": [0.25]}, {"device_id": "dev-A", "features": [2]}]}


class HybridForecastTests(unittest.TestCase):
    def setUp(self):
        self.backbone = Mock(return_value={
            "grid": GRID,
            # Fit-model inference may use a different device order.
            "curves": [
                {"device_id": "dev-A", "curve": [-0.0, -2.0], "status": ["ok", "ok"]},
                {"device_id": "dev-Z", "curve": [1.0, None], "status": ["ok", "missing"]},
            ]
        })
        self.load = Mock(return_value=BUNDLE)
        self.validate = Mock(return_value=BUNDLE)

        def gate(_, rows):
            self.assertEqual(rows[0], {
                "device_id": "dev-Z", "features": [0.25], "branch_id": "up", "voltage_v": 1 / 3,
            })
            return [{k: v for k, v in row.items() if k != "features"} | {
                "eligible": row["device_id"] == "dev-Z",
                "reason": "CERTIFIED" if row["device_id"] == "dev-Z" else "NO_CERTIFICATE",
            } for row in reversed(rows)]

        def native(binary, artifact, rows, **kwargs):
            self.assertEqual(rows, [{"device_id": "dev-Z", "branch_id": "up", "voltage_v": 1 / 3}])
            self.assertEqual(binary, "native-binary")
            self.assertEqual(artifact, {"saved": "native"})
            self.assertEqual(kwargs, {
                "roster": [{"device_id": "dev-Z", "features": [0.25], "process_id": "forecast-query"}],
                "branches": ["up", "down"], "voltage_scale_v": 1.0,
            })
            return [dict(row, residual_asinh=16.0) for row in rows]

        self.gate = Mock(side_effect=gate)
        self.native = Mock(side_effect=native)
        dependency = patch("tools.predict_iv_portable_hybrid._components", return_value=(
            self.load, self.validate, self.backbone, self.gate, self.native,
        ))
        dependency.start()
        self.addCleanup(dependency.stop)

    def test_native_only_certified_nonabsent_and_exact_backbone_rollback(self):
        out = predict_hybrid("native-binary", BUNDLE, QUERY)
        self.validate.assert_called_once_with(BUNDLE)
        self.native.assert_called_once()
        self.assertEqual([r["device_id"] for r in out["rows"]], ["dev-Z", "dev-Z", "dev-A", "dev-A"])
        a, b, c, d = out["rows"]
        self.assertEqual(a["state"], "APPLIED")
        self.assertAlmostEqual(math.asinh(a["current_a"]), math.asinh(1.0) + 0.5 * 0.125)
        self.assertLessEqual(abs(a["realized_correction_asinh"]), a["correction_bound_asinh"])
        self.assertEqual(b["state"], "BASELINE_ABSENT")
        self.assertIsNone(b["current_a"])
        self.assertTrue(b["gate_eligible"])
        self.assertEqual(c["gate_reason"], "NO_CERTIFICATE")
        self.assertEqual(c["state"], "GATE_ROLLBACK")
        self.assertEqual(math.copysign(1.0, c["current_a"]), -1.0)
        self.assertEqual(d["current_a"], -2.0)

    def test_zero_shrinkage_never_uses_native_and_keeps_claims_separate(self):
        out = predict_hybrid(None, BUNDLE | {"shrinkage": 0.0, "residual": None}, QUERY)
        self.native.assert_not_called()
        self.assertEqual([r["current_a"] for r in out["rows"]], [1.0, None, -0.0, -2.0])
        self.assertEqual(out["rows"][0]["state"], "ZERO_SHRINKAGE")
        self.assertEqual(out["baseline"][1]["status"], "missing")

    def test_query_labels_duplicate_ids_width_and_nonfinite_rejected_before_inference(self):
        for rows in [
            [dict(QUERY["rows"][0], y=[0.0])],
            [dict(QUERY["rows"][0], process_id="test")],
            QUERY["rows"] + QUERY["rows"],
            [{"device_id": "dev-3", "features": [0.0, 0.0]}],
            [{"device_id": "dev-3", "features": [float("inf")]}],
            [{"device_id": "dev-3", "features": [True]}],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                predict_hybrid("native-binary", BUNDLE, {"rows": rows})
        self.native.assert_not_called()
        self.backbone.assert_not_called()

    def test_route_rejects_incomplete_or_altered_component_outputs(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            predict_hybrid(None, BUNDLE, QUERY)
        self.native.side_effect = None
        self.native.return_value = [
            {"device_id": "dev-Z", "branch_id": "WRONG", "voltage_v": 1 / 3, "residual_asinh": 0.0},
        ]
        with self.assertRaisesRegex(ValueError, "unknown"):
            predict_hybrid("native-binary", BUNDLE, QUERY)
        self.gate.side_effect = None
        self.gate.return_value = []
        with self.assertRaisesRegex(ValueError, "roster"):
            predict_hybrid("native-binary", BUNDLE, QUERY)
        self.backbone.return_value["grid"] = list(reversed(GRID))
        with self.assertRaisesRegex(ValueError, "grid"):
            predict_hybrid("native-binary", BUNDLE, QUERY)

    def test_pinned_cli_and_exclusive_commit(self):
        self.load.return_value = BUNDLE | {"shrinkage": 0.0, "residual": None}
        digest = lambda b: hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            model, query, out = (d / name for name in ("bundle", "query", "out"))
            model.write_bytes(b"pinned fixture")
            query.write_text(json.dumps(QUERY))
            cmd = [
                "--bundle", str(model), "--bundle-sha256", digest(model.read_bytes()),
                "--query", str(query), "--query-sha256", digest(query.read_bytes()),
                "--out", str(out),
            ]
            with contextlib.redirect_stderr(io.StringIO()):
                query.write_bytes(b"tampered")
                with self.assertRaises(SystemExit):
                    main(cmd)
                self.assertFalse(out.exists())
                duplicate = b'{"rows":[],"rows":[]}'
                query.write_bytes(duplicate)
                with self.assertRaises(SystemExit):
                    main([digest(duplicate) if x == cmd[7] else x for x in cmd])
                self.assertFalse(out.exists())
                query.write_text(json.dumps(QUERY))
                self.assertEqual(main(cmd), 0)
                payload = out.read_bytes()
                self.assertEqual(json.loads(payload)["query_sha256"], digest(query.read_bytes()))
                with self.assertRaises(SystemExit):
                    main(cmd)
                self.assertEqual(out.read_bytes(), payload)
