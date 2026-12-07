#!/usr/bin/env python3
"""Whole-device/process forecast with nested physical-backbone residuals.

Fit signed sinh on each eligible training partition. Build residuals from
cross-fitted predictions inside the relevant partition, not from fitted curves
on their own training devices. For each inner validation group, rebuild the
whole fit stack with that group removed (including the upstream OOF producers).
Choose from fixed shrinkage levels at matched support, then refit on the outer
training groups. Without clear support or inner gain the original fitted
physical prediction is returned. The outer-held currents are forbidden.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .build_iv_nested_residual_folds import build_nested
    from .compose_iv_physics_residual import _asinh_scaled as _z, apply, compose
    from .fit_iv_native_residual import predict_residual
    from .iv_residual_support_gate import gate as support_gate
    from .predict_curve_pooled_sinh import predict as physical_predict
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import array, shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
    from .select_iv_residual_shrinkage import select
else:
    from build_iv_nested_residual_folds import build_nested
    from compose_iv_physics_residual import _asinh_scaled as _z, apply, compose
    from fit_iv_native_residual import predict_residual
    from iv_residual_support_gate import gate as support_gate
    from predict_curve_pooled_sinh import predict as physical_predict
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import array, shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output
    from select_iv_residual_shrinkage import select

SCHEMA = "clotho.iv_nested_physics_residual.v1"
MAX_ROWS = 12_000
MAX_FITS = 124
MAX_WORK_PAIRS = 420_000
KEYS = ("schema_version", "roster", "outer_axis", "outer_fold_id", "grid",
        "voltage_scale_v", "current_scale_a", "cap_asinh", "ridge_alpha", "physics",
        "gate", "selection")
ROW = ("device_id", "branch_id", "voltage_v")
TRAIN = (*ROW, "current_a")


def _value(x):
    if type(x) not in (float, int) or abs(x) > 1e12 or not math.isfinite(x):
        raise ValueError("expected finite bounded input")
    return float(x)


def _canonical_hash(obj):
    return sha256(json.dumps(obj, ensure_ascii=True, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _key(row):
    return tuple(row[k] for k in ROW)


def _point(device, branch, voltage):
    return dict(device_id=device, branch_id=branch, voltage_v=voltage)


class Forecast:
    def __init__(self, plan, training, binary, predict_submodel):
        shape(plan, KEYS)
        if plan["schema_version"] != SCHEMA:
            raise ValueError("unknown nested physics residual schema")
        self.plan = plan
        self.schedule = build_nested(plan["roster"], plan["outer_axis"], plan["outer_fold_id"])
        self.outer = self.schedule["outer"]
        train_ids = set(self.outer["train_device_ids"])
        self.roster = {r["device_id"]: r for r in plan["roster"]}
        self.grid = []
        for q in array(plan["grid"], MAX_ROWS):
            shape(q, ("branch", "voltage"))
            if type(q["branch"]) is not str:
                raise ValueError("expected frozen branch ID")
            self.grid.append((q["branch"], _value(q["voltage"])))
        self.branches = list(dict.fromkeys(b for b, _ in self.grid))
        self.coord = set(self.grid)
        if len(self.grid) != len(self.coord) or not self.branches:
            raise ValueError("frozen grid repeats a physical branch voltage")
        options = plan["physics"]
        shape(options, ("v0_volts", "min_devices", "amplitude_ridge"))
        self.physics = {**options, "grid": plan["grid"]}
        self.scale = _value(plan["current_scale_a"])
        self.cap = _value(plan["cap_asinh"])
        self.voltage_scale = _value(plan["voltage_scale_v"])
        self.ridge = _value(plan["ridge_alpha"])
        if not 0 < self.scale or not 0 < self.cap or not 0 < self.voltage_scale or not 0 < self.ridge:
            raise ValueError("fixed numeric scales, cap and ridge must be positive")
        if any(abs(v) > self.voltage_scale for _, v in self.grid):
            raise ValueError("fixed voltage scale does not cover grid")
        self.selection_params = plan["selection"]
        shape(self.selection_params, ("lambdas", "min_macro_improvement",
                                      "max_group_harm", "min_groups"))
        # Validate selector and gate inputs even when enrollment forces full rollback.
        if _value(self.selection_params["min_macro_improvement"]) < 1e-10:
            raise ValueError("shrinkage requires a positive gain above binary64 replay tolerance")
        shape(plan["gate"], ("feature_scales", "radius", "min_processes"))
        self.observed = {}
        if (len(self.grid) * len(plan["roster"]) > MAX_ROWS or
                self._expected_fits() > MAX_FITS or
                self._expected_fits() * len(self.grid) * len(train_ids) > MAX_WORK_PAIRS):
            raise ValueError("nested fit exceeds fixed work budget")
        for row in array(training, MAX_ROWS):
            shape(row, TRAIN)
            d, b, v = row["device_id"], row["branch_id"], _value(row["voltage_v"])
            if type(d) is not str or d not in train_ids:
                raise ValueError("held or unknown device present in observations")
            if type(b) is not str or (b, v) not in self.coord:
                raise ValueError("training observation on an unplanned branch voltage")
            if (d, b, v) in self.observed:
                raise ValueError("training observations repeat a frozen knot")
            y = row["current_a"]
            self.observed[d, b, v] = None if y is None else _value(y)
        if not any(y is not None for y in self.observed.values()):
            raise ValueError("outer fold has no supervised current rows")
        self.bin = binary
        self.predict_submodel = predict_submodel

    def _expected_fits(self):
        return 1 + len(self.schedule["crossfit"]) + sum(2 + len(x["crossfit"])
                  for x in self.schedule["validation"]) + bool(self.schedule["crossfit"])

    def grid_rows(self, ids):
        return [_point(d, b, v) for d in ids for b, v in self.grid]

    def physics_forecast(self, train_ids, validation_ids):
        def at(d, observed):
            row = {"device_id": d, "features": self.roster[d]["features"]}
            if observed:
                row["y"] = [self.observed.get((d, b, v)) for b, v in self.grid]
            return row
        pred = physical_predict(self.physics, {"rows": [at(d, True) for d in train_ids]},
                                {"rows": [at(d, False) for d in validation_ids]})
        got = [(r["branch"], float(Fraction(r["voltage"]))) for r in pred["grid"]]
        if got != self.grid:
            raise ValueError("physics output does not retain frozen grid")
        result = [dict(_point(device["device_id"], b, v), current_a=y)
                  for device in pred["curves"]
                  for (b, v), y in zip(self.grid, device["curve"], strict=True)]
        if map_keys(result).keys() != map_keys(self.grid_rows(validation_ids)).keys():
            raise ValueError("physics output does not retain requested device knots")
        return result

    def residual_train(self, folds):
        result = []
        for inner in folds:
            forecast = self.physics_forecast(inner["train_device_ids"], inner["test_device_ids"])
            for c in forecast:
                at = _key(c)
                seen = self.observed.get(at)
                base = c["current_a"]
                if seen is not None and base is not None:
                    result.append(dict(_point(*at),
                                       residual_asinh=_z(seen, self.scale) - _z(base, self.scale)))
        return result

    def residual_forecast(self, train_ids, validation_ids, folds):
        fit = self.residual_train(folds)
        search = {}
        for row in fit:
            d, b, v = _key(row)
            search.setdefault(d, {}).setdefault(b, []).append([v, v])
        known = [dict(self.roster[d], branches={b: sorted(vv) for b, vv in observed.items()})
                 for d, observed in sorted(search.items())]
        queries = self.grid_rows(validation_ids)
        enabled = () if len(known) < 2 else map_keys(support_gate(
            self.plan["gate"], known,
            [dict(q, features=self.roster[q["device_id"]]["features"]) for q in queries]))
        keys = [q for q in queries if enabled and enabled[_key(q)]["eligible"]]
        if not keys:
            return (dict((_key(q), None) for q in queries), None, _canonical_hash(fit))
        raw = self.predict_submodel(self.bin, fit, keys,
                    roster=[self.roster[d] for d in (*train_ids, *validation_ids)],
                    branches=self.branches, voltage_scale_v=self.voltage_scale,
                    ridge_alpha=self.ridge)
        values = map_keys(raw["rows"])
        if values.keys() != map_keys(keys).keys():
            raise ValueError("native residual did not cover every authorized query knot")
        return ({_key(q): values[_key(q)]["residual_asinh"] if _key(q) in values else None
                 for q in queries}, raw["fitted_model_sha256"], _canonical_hash(fit))

    def choose_shrinkage(self):
        train_ids = self.outer["train_device_ids"]
        held = self.outer["test_device_ids"]
        past, receipts = [], []
        selection_plan = {**self.selection_params, "outer_held_device_ids": held,
                          "outer_train_roster": [{k: self.roster[d][k] for k in ("device_id", "process_id")}
                                                 for d in train_ids],
                          "knots": self.grid_rows(train_ids)}
        select(selection_plan, [])  # validate frozen selection before fitting
        if self.schedule["status"] == "READY":
            for fold in self.schedule["validation"]:
                a, b = (fold["fold"][k] for k in ("train_device_ids", "test_device_ids"))
                base = self.physics_forecast(a, b)
                residuals, model_hash, training_hash = self.residual_forecast(a, b, fold["crossfit"])
                # This digest is computed before joining scored validation truth.
                receipt = {"fold": fold["fold"]["fold_id"], "residual_training_sha256": training_hash,
                           "model_sha256": model_hash,
                           "forecast_sha256": _canonical_hash([
                              [p, residuals[_key(p)]] for p in base])}
                receipts.append(receipt)
                for p in base:
                    at = _key(p)
                    y = self.observed.get(at)
                    current = p["current_a"]
                    if y is not None and current is not None:
                        r = residuals[at]
                        if r is not None:
                            r = max(-self.cap, min(self.cap, r))
                            # Score only a correction whose floating-point realization
                            # matches the selection law at every predeclared weight.
                            grid = self.selection_params["lambdas"]
                            if any(not math.isclose(
                                    apply(current, r, True, self.scale, w, self.cap)
                                    ["realized_correction_asinh"], w*r,
                                    rel_tol=1e-13, abs_tol=1e-12)
                                    for w in grid):
                                r = None
                        past.append(dict(_point(*at), baseline_asinh=_z(current, self.scale),
                                         truth_asinh=_z(y, self.scale), gate=r is not None,
                                         residual_asinh=r))
        return select(selection_plan, past), receipts

    def execute(self):
        train_ids = self.outer["train_device_ids"]
        held = self.outer["test_device_ids"]
        selection, receipts = self.choose_shrinkage()
        lam = selection["lambda"]
        baseline = self.physics_forecast(train_ids, held)
        forecast = self.grid_rows(held)
        if lam > 0:
            resid, model_hash, training_hash = self.residual_forecast(
                train_ids, held, self.schedule["crossfit"])
        else:
            resid, model_hash, training_hash = ({_key(k): None for k in forecast}, None, None)
        arguments = dict(current_scale_a=self.scale, shrinkage=lam, cap_asinh=self.cap)
        combined = compose(arguments, baseline,
                           [dict(k, residual_asinh=resid[_key(k)]) for k in forecast],
                           [dict(k, eligible=lam == 0 or resid[_key(k)] is not None) for k in forecast])
        return {"outer_fold": self.outer, "nesting_status": self.schedule["status"],
                "nested_validation_receipts": receipts, "selection": selection,
                "final_residual_artifact_sha256": model_hash,
                "final_residual_training_sha256": training_hash,
                "baseline": baseline, "rows": combined}


def map_keys(rows):
    out = {_key(r): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate forecast keys")
    return out


def run(binary, plan_bytes, train_bytes, predict_submodel=predict_residual):
    plan, training = (json.loads(raw, object_pairs_hook=unique_fields)
                      for raw in (plan_bytes, train_bytes))
    result = Forecast(plan, training, binary, predict_submodel).execute()
    return dict(result, schema_version="clotho.iv_nested_residual_forecast.v1",
                plan_sha256=sha256(plan_bytes).hexdigest(),
                training_sha256=sha256(train_bytes).hexdigest(),
                scope="FROZEN_OUTER_PRE_READ_GRID_NOT_OBSERVED")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "plan", "train", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("plan", "train"):
        p.add_argument("--"+key+"-sha256", required=True)
    args = p.parse_args(argv)
    try:
        result = run(args.binary.resolve(strict=True), pinned(args.plan,args.plan_sha256),
                     pinned(args.train,args.train_sha256))
        raw = (json.dumps(result, separators=(",",":"), allow_nan=False) + "\n").encode()
        if len(raw)>8_000_000:
            raise ValueError("nested forecast exceeds output budget")
        write_new_output(args.out, raw)
    except (ValueError,OSError,ArithmeticError,RecursionError,subprocess.SubprocessError) as e:
        p.exit(2, f"nested physical forecast rejected: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
