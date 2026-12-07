#!/usr/bin/env python3
"""Train/forecast two signed I–V Ridge designs on one frozen physical holdout.

The plan is a pre-read roster including voltage commands and fixed model
hyperparameters. Training and its SHA pin are separate from the plan. Held
current measurements are not an input to this command, including for tuning.
Finite missing training currents are represented by null and are not imputed.
Output is forecast-only, including where a held voltage has no trusted read;
run a paired measured-support score separately, after forecasting.
"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .build_predictive_iv_folds import build_folds
    from .iv_preread_voltage_basis import columns, encode_row
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_branch_curve_grid import array, shape, unique_fields
    from .prepare_portable_ridge_queries import write_new_output
else:
    from build_predictive_iv_folds import build_folds
    from iv_preread_voltage_basis import columns, encode_row
    from predict_native_ridge_curve_grid import pinned
    from prepare_branch_curve_grid import array, shape, unique_fields
    from prepare_portable_ridge_queries import write_new_output

ARMS = {"ridge_scalar": 1, "ridge_branch_interactions": 3}
TARGET = "current_a"
MAX_ROWS = 18_000
MAX_CELLS = 160_000
PLAN_KEYS = ("schema_version", "roster", "axis", "fold_id", "branches",
             "voltage_scale_v", "ridge_alpha")


def _num(value):
    if type(value) not in (float, int) or abs(value) > 1e12 or not math.isfinite(value):
        raise ValueError("expected finite bounded numeric value")
    return float(value)


def _prepare(plan, train):
    shape(plan, PLAN_KEYS)
    if plan["schema_version"] != "clotho.iv_native_fold.v1":
        raise ValueError("unexpected native fold schema")
    folds = build_folds(plan["roster"], plan["axis"])
    fold = next((f for f in folds if f["fold_id"] == plan["fold_id"]), None)
    if fold is None:
        raise ValueError("unknown frozen fold")
    roster = {r["device_id"]: r for r in plan["roster"]}
    fcount = len(plan["roster"][0]["features"])
    scale, alpha = _num(plan["voltage_scale_v"]), _num(plan["ridge_alpha"])
    if not scale > 0 or not 0 < alpha <= 1e6:
        raise ValueError("positive voltage scale and fixed ridge alpha required")
    branches, coordinates = [], []
    for b in array(plan["branches"], 12):
        shape(b, ("branch_id", "direction", "voltage_v"))
        bid, direction = b["branch_id"], b["direction"]
        if not isinstance(bid, str) or bid in branches or direction not in ("UP", "DOWN"):
            raise ValueError("invalid/repeated frozen branch")
        volts = [_num(v) for v in array(b["voltage_v"], MAX_ROWS, 2)]
        if any(a >= c if direction == "UP" else a <= c for a, c in zip(volts, volts[1:])):
            raise ValueError("frozen voltage grid must follow acquisition direction")
        if any(abs(v) > scale for v in volts):
            raise ValueError("frozen query grid exceeds voltage scale")
        branches.append(bid)
        coordinates.extend((bid, v) for v in volts)
    fnames = {k: columns(fcount, degree, branches) for k, degree in ARMS.items()}
    if (len(coordinates) * len(fold["test_device_ids"]) > MAX_ROWS or
            len(coordinates) * len(fold["test_device_ids"]) * max(map(len, fnames.values()))
            > MAX_CELLS):
        raise ValueError("frozen fold exceeds prediction workspace budget")
    train_ids = set(fold["train_device_ids"])
    seen, active_devices, active_branches, labeled = set(), set(), set(), []
    for row in array(train, MAX_ROWS):
        shape(row, ("device_id", "branch_id", "voltage_v", "current_a"))
        d, b, v = row["device_id"], row["branch_id"], _num(row["voltage_v"])
        if type(d) is not str or d not in train_ids:
            raise ValueError("held or unknown device present in training observations")
        if type(b) is not str or b not in branches or abs(v) > scale:
            raise ValueError("training voltage or branch not within frozen domain")
        if (d, b, v) in seen:
            raise ValueError("repeated raw knot: freeze sweep/replicate policy before fitting")
        seen.add((d, b, v))
        if row["current_a"] is not None:
            labeled.append((d, b, v, _num(row["current_a"])))
            active_devices.add(d)
            active_branches.add(b)
    if active_devices != train_ids or active_branches != set(branches):
        raise ValueError("training fold lacks labeled support for enrolled device or branch")
    if len(labeled) * max(map(len, fnames.values())) > MAX_CELLS:
        raise ValueError("frozen fold exceeds fit workspace budget")
    query = [(d, b, v) for d in fold["test_device_ids"] for b, v in coordinates]
    return fold, roster, branches, fnames, scale, alpha, labeled, query


def _invoke(binary, args):
    result = subprocess.run([str(binary), *args], capture_output=True, timeout=60, check=False)
    if result.returncode:
        raise ValueError(f"native Ridge {args[0]} did not complete ({result.returncode})")


def _write_csv(path, header, data):
    with path.open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data)


def _bounded_bytes(path, limit):
    with path.open("rb") as f:
        buf = f.read(limit + 1)
    if not buf or len(buf) > limit:
        raise ValueError("missing or oversized native output")
    return buf


def _native_arm(binary, invoke, labeled, query, roster, branches, scale, alpha, names, degree):
    def x(d, b, v):
        return encode_row(v, b, roster[d]["features"], scale, degree, branches)
    with TemporaryDirectory(prefix="clotho-iv-holdout-") as work:
        w = Path(work)
        tr, q, a, result = (w / p for p in ("fit.csv", "query.csv", "artifact.json", "pred.csv"))
        _write_csv(tr, [*names, TARGET], ((*x(d, b, v), y) for d, b, v, y in labeled))
        invoke(binary, ["fit", "--csv", str(tr), "--target", TARGET,
                        "--features", ",".join(names), "--model", "ridge",
                        "--alpha", str(alpha), "--out", str(a), "--ridge-inference", "true"])
        raw = _bounded_bytes(a, 128_000)
        model = json.loads(raw, object_pairs_hook=unique_fields)
        shape(model, ("schema_version", "features", "target", "model", "state"))
        if (model["schema_version"] != "clotho.ridge_inference.v1" or model["features"] != names
                or model["target"] != TARGET or model["model"] != "ridge"):
            raise ValueError("unexpected fitted artifact contract")
        tr.unlink()
        _write_csv(q, names, (x(d, b, v) for d, b, v in query))
        invoke(binary, ["predict", "--artifact", str(a), "--csv", str(q), "--out",
                        str(result), "--ridge-inference", "true"])
        _bounded_bytes(result, 2_000_000)
        with result.open(encoding="ascii", newline="") as f:
            csv_rows = csv.reader(f, strict=True)
            if next(csv_rows, None) != ["row_index", "prediction"]:
                raise ValueError("unexpected native prediction format")
            values = []
            for k in range(len(query)):
                r = next(csv_rows, ())
                if len(r) != 2 or r[0] != str(k) or len(r[1]) > 60:
                    raise ValueError("native row order/count differs from frozen query")
                values.append(_num(float(r[1])))
            if next(csv_rows, None) is not None:
                raise ValueError("native emitted extra predictions")
    return values, {"fitted_model_sha256": sha256(raw).hexdigest(),
                    "fitted_model_bytes": len(raw)}


def run(binary, plan_bytes, train_bytes, invoke=_invoke):
    plan = json.loads(plan_bytes, object_pairs_hook=unique_fields)
    train = json.loads(train_bytes, object_pairs_hook=unique_fields)
    fold, roster, branches, all_names, scale, alpha, labeled, query = _prepare(plan, train)
    rows, fits = [], {}
    for arm, degree in ARMS.items():
        values, fits[arm] = _native_arm(binary, invoke, labeled, query, roster, branches,
                                        scale, alpha, all_names[arm], degree)
        rows.extend({"arm": arm, "device_id": d, "branch_id": b,
                     "voltage_v": v, "current_a": y} for (d, b, v), y in zip(query, values))
    # Mark extrapolation based only on pre-read features; marginal containment
    # does not establish joint support or validation on different materials.
    xtrain = [roster[d]["features"] for d in fold["train_device_ids"]]
    outside = [d for d in fold["test_device_ids"] if any(not min(col) <= value <= max(col)
               for col, value in zip(zip(*xtrain), roster[d]["features"]))]
    return {"schema_version": "clotho.iv_native_fold_forecast.v1", "fold": fold,
            "axis": plan["axis"], "prediction_scope": "FROZEN_GRID_NOT_OBSERVED",
            "held_outside_train_marginal_feature_range": outside,
            "plan_sha256": sha256(plan_bytes).hexdigest(),
            "training_sha256": sha256(train_bytes).hexdigest(),
            "fit_rows": len(labeled), "fits": fits, "rows": rows}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("binary", "plan", "train", "out"):
        p.add_argument("--" + f, type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--train-sha256", required=True)
    a = p.parse_args(argv)
    try:
        out = run(a.binary.resolve(strict=True), pinned(a.plan, a.plan_sha256),
                  pinned(a.train, a.train_sha256))
        raw = (json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n").encode()
        if len(raw) > 8_000_000:
            raise ValueError("forecast exceeds output cap")
        write_new_output(a.out, raw)
    except (ValueError, OSError, ArithmeticError, subprocess.SubprocessError, csv.Error,
            RecursionError) as e:
        p.exit(2, f"native whole-device/process forecast rejected: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
