#!/usr/bin/env python3
"""Fit an offline signed I–V hybrid on one frozen, physical outer partition.

Each inner validation optimizes the same conservative portable certificate
used by deployment, rebuilt inside that validation's training scope. This
does not equate coarse-cell screening to the more permissive point gate.
Fit emits a model bundle, not enrolled rows; the training protocol remains
separate. Inference never needs this command or its inputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .iv_portable_hybrid_bundle import build_bundle, write_bundle
    from .iv_portable_native_residual import fit_native, infer_native
    from .iv_portable_sinh_backbone import fit_backbone
    from .iv_portable_support_certificate import certify, query_certificate
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import shape, unique_fields
    from .run_iv_nested_physics_residual import Forecast, _canonical_hash, _key, map_keys
else:
    from iv_portable_hybrid_bundle import build_bundle, write_bundle
    from iv_portable_native_residual import fit_native, infer_native
    from iv_portable_sinh_backbone import fit_backbone
    from iv_portable_support_certificate import certify, query_certificate
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import shape, unique_fields
    from run_iv_nested_physics_residual import Forecast, _canonical_hash, _key, map_keys

SCHEMA = "clotho.iv_portable_hybrid_fit_plan.v1"


class PortableForecast(Forecast):
    def __init__(self, fit_plan, training, binary):
        shape(fit_plan, ("schema_version", "nested_plan", "feature_cells"))
        if fit_plan["schema_version"] != SCHEMA:
            raise ValueError("unexpected portable hybrid fit plan schema")
        super().__init__(fit_plan["nested_plan"], training, binary, predict_submodel=None)
        self.certificate_plan = dict(self.plan["gate"], grid=self.plan["grid"],
                                     cells=fit_plan["feature_cells"])
        # Validate the declared public cells even if there is no useful residual.
        self.empty_certificate = certify(self.certificate_plan, [])

    def portable_certificate(self, fit):
        by_device = {}
        for row in fit:
            d, b, v = _key(row)
            by_device.setdefault(d, {}).setdefault(b, []).append([v, v])
        known = [dict(self.roster[d], branches={b: sorted(vv) for b, vv in branches.items()})
                 for d, branches in sorted(by_device.items())]
        return certify(self.certificate_plan, known)

    def fit_correction(self, fit, scope_ids):
        return fit_native(self.bin, fit, roster=[self.roster[d] for d in scope_ids],
                          branches=self.branches, voltage_scale_v=self.voltage_scale,
                          ridge_alpha=self.ridge)

    def residual_forecast(self, train_ids, validation_ids, folds):
        """Curve targets used for λ selection see the deployment's cell rule."""
        fit = self.residual_train(folds)
        certificate = self.portable_certificate(fit)
        queries = self.grid_rows(validation_ids)
        gate_rows = query_certificate(certificate,
            [dict(q, features=self.roster[q["device_id"]]["features"]) for q in queries])
        checked = map_keys(gate_rows)
        if checked.keys() != map_keys(queries).keys():
            raise ValueError("certificate did not retain the frozen validation knots")
        enabled = [q for q in queries if checked[_key(q)]["eligible"]]
        result = dict((_key(q), None) for q in queries)
        if not enabled:
            return result, None, _canonical_hash(fit)
        model = self.fit_correction(fit, train_ids)
        forecast = infer_native(self.bin, model, enabled,
                    roster=[{"device_id": d, "features": self.roster[d]["features"]}
                            for d in validation_ids],
                    branches=self.branches, voltage_scale_v=self.voltage_scale)
        expected = set(map_keys(enabled))
        predicted = map_keys(forecast)
        if expected != set(predicted):
            raise ValueError("native forecast differs from authorized validation knot set")
        result.update((k, row["residual_asinh"]) for k, row in predicted.items())
        return result, _canonical_hash(model), _canonical_hash(fit)

    def fitted_bundle(self):
        selection, nested = self.choose_shrinkage()
        scope = self.outer["train_device_ids"]
        backbone = fit_backbone(self.physics, {"rows": [
            {"device_id": d, "features": self.roster[d]["features"],
             "y": [self.observed.get((d, b, v)) for b, v in self.grid]}
            for d in scope]})
        weight = selection["lambda"]
        certificate = self.empty_certificate
        residual = None
        reason = "ROLLBACK_INNER_SELECTION"
        if weight:
            fit = self.residual_train(self.schedule["crossfit"])
            certificate = self.portable_certificate(fit)
            if any(any(row) for row in certificate["eligible"]):
                residual = self.fit_correction(fit, scope)
                reason = "DEPLOY_CERTIFIED_CORRECTION"
            else:
                weight = 0.0
                reason = "ROLLBACK_NO_FINAL_CERTIFIED_CELL"
        model = build_bundle(backbone=backbone, certificate=certificate, residual=residual,
                             current_scale_a=self.scale, shrinkage=weight,
                             cap_asinh=self.cap, voltage_scale_v=self.voltage_scale)
        # Selection receipts are local evidence; never serialize into the model.
        return model, {"nesting_status": self.schedule["status"], "selection": selection,
                       "nested_receipts": nested, "deployment_state": reason}


def fit_hybrid(binary, plan_bytes, train_bytes):
    plan, training = (json.loads(raw, object_pairs_hook=unique_fields)
                      for raw in (plan_bytes, train_bytes))
    model, receipt = PortableForecast(plan, training, binary).fitted_bundle()
    return model, dict(receipt, plan_sha256=sha256(plan_bytes).hexdigest(),
                       training_sha256=sha256(train_bytes).hexdigest())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("binary", "plan", "train", "out"):
        p.add_argument("--" + item, type=Path, required=True)
    for item in ("plan", "train"):
        p.add_argument("--" + item + "-sha256", required=True)
    args = p.parse_args(argv)
    try:
        model, receipt = fit_hybrid(args.binary.resolve(strict=True),
                      pinned(args.plan, args.plan_sha256), pinned(args.train, args.train_sha256))
        write_bundle(args.out, model)
        print(json.dumps({"deployment_state": receipt["deployment_state"],
                          "fit_plan_sha256": receipt["plan_sha256"],
                          "model_shrinkage": model["shrinkage"]}, allow_nan=False))
    except (ValueError, OSError, ArithmeticError, RecursionError, subprocess.SubprocessError) as error:
        p.exit(2, f"portable hybrid fit rejected: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
