import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_run_iv_nested_physics_residual import fixture, payload, training
from tools.fit_iv_portable_hybrid import SCHEMA, fit_hybrid
from tools.iv_portable_hybrid_bundle import bundle_bytes, load_bundle
from tools.predict_iv_portable_hybrid import predict_hybrid
from tools.run_iv_nested_physics_residual import run


def spec(cells):
    plan, truth = fixture()
    return {"schema_version": SCHEMA, "nested_plan": plan, "feature_cells": cells}, truth


class PortableHybrid(unittest.TestCase):
    def test_export_cannot_read_outer_held_labels(self):
        plan, rows = spec([[[-1, -1]], [[0, 0]], [[1, 1]]])
        with self.assertRaisesRegex(ValueError, "held or unknown"):
            fit_hybrid(Path("never invoked"), payload(plan), payload(rows))

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
    def test_real_fit_publish_query_without_any_fit_capability(self):
        binary = Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True)
        plan, truth = spec([[[-1, -1]], [[0, 0]], [[1, 1]]])
        tr = payload(training(truth))
        queries = {"rows": [{"device_id": f"d4-{k}", "features": [k-1.0]} for k in range(3)]}
        old = run(binary, payload(plan["nested_plan"]), tr)
        self.assertEqual(old["selection"]["lambda"], 1.0)
        with TemporaryDirectory() as d:
            d = Path(d)
            train = d / "fit-only.json"
            train.write_bytes(tr)
            model, receipt = fit_hybrid(binary, payload(plan), train.read_bytes())
            self.assertEqual(receipt["deployment_state"], "DEPLOY_CERTIFIED_CORRECTION")
            self.assertEqual(model["shrinkage"], 1.0)
            raw = bundle_bytes(model)
            self.assertLess(len(raw), 20_000)
            self.assertNotIn(b"d0-0", raw)
            self.assertNotIn(b"nested_receipts", raw)
            self.assertNotIn(b"train_device_ids", raw)
            train.unlink()
            self.assertFalse(train.exists())
            runtime = d / "predict-only"
            runtime.write_text('#!/bin/sh\n[ "$1" = "predict" ] || exit 99\nexec '
                               + json.dumps(str(binary)) + ' "$@"\n')
            runtime.chmod(0o700)
            result = predict_hybrid(runtime, load_bundle(raw), queries)
        self.assertEqual(len(result["rows"]), len(old["rows"]))
        z = lambda rows: {(r["device_id"], r["branch_id"], r["voltage_v"]): r["current_a"]
                          for r in rows}
        self.assertEqual(z(result["rows"]), z(old["rows"]))
        self.assertEqual(z(result["baseline"]), z(old["baseline"]))
        self.assertTrue(all(r["gate_eligible"] for r in result["rows"]))

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
    def test_coarse_scope_is_selected_conservatively_not_copied_from_point_gate(self):
        binary = Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True)
        plan, truth = spec([[[-2, 2]]])    # Contains center but not within train marginals.
        model, fit = fit_hybrid(binary, payload(plan), payload(training(truth)))
        self.assertEqual(fit["selection"]["coverage"]["enabled_knots"], 0)
        self.assertEqual(fit["selection"]["lambda"], 0.0)
        self.assertEqual(model["shrinkage"], 0.0)
        self.assertIsNone(model["residual"])
        query = {"rows": [{"device_id": "d4-1", "features": [0]}]}
        result = predict_hybrid(None,load_bundle(bundle_bytes(model)),query)
        self.assertEqual([r["current_a"] for r in result["rows"]],
                         [r["current_a"] for r in result["baseline"]])
        self.assertTrue(all(not r["gate_eligible"] for r in result["rows"]))
