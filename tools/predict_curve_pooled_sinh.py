#!/usr/bin/env python3
"""Pooled static signed-sinh competitor for a completely held-out process.

For each branch, compare a constant A and a regularized affine preread model
with A=max(0, affine(features)), in I=A*sinh(V/V0). Select from a frozen V0
grid by equally weighting devices, then observed knots within each device.
The affine model is a ridge proposal followed by nonnegative projection, not
a claim to globally optimize clipped loss. Query rows cannot influence fit.
Voltage predictions are supported only within the branch's observed training
range (not necessarily at observed knots). Preread extrapolation is allowed
and flagged; this is a static reference, not a switching-dynamics model.

This uses only the conduction form discussed in Jiang et al. SISPAD 2014
(10.1109/SISPAD.2014.6931558), not model code or fitted device parameters.
"""
import argparse
from collections import defaultdict
import json
import math

if __package__:
    from .predict_curve_signed_sinh_baseline import (
        MAX_CANDIDATES, MAX_DEVICES, MAX_GRID, MIN_SQUAREABLE_NORMALIZED,
        _fields, _id, _list, _number, _read, _shape,
    )
else:
    from predict_curve_signed_sinh_baseline import (
        MAX_CANDIDATES, MAX_DEVICES, MAX_GRID, MIN_SQUAREABLE_NORMALIZED,
        _fields, _id, _list, _number, _read, _shape,
    )

MAX_FEATURES = 12
MAX_WORK = 3_000_000
MAX_QUERY_SCALED = 1e6


def _rows(doc, grid_width, labeled, width=None):
    _fields(doc, "rows")
    seen = set()
    out = []
    for row in _list(doc["rows"], 1, MAX_DEVICES):
        _fields(row, "device_id features y" if labeled else "device_id features")
        device = _id(row["device_id"])
        if device in seen:
            raise ValueError("duplicate canonical device identity")
        seen.add(device)
        values = _list(row["features"], 0, MAX_FEATURES)
        if width is None:
            width = len(values)
        if len(values) != width:
            raise ValueError("inconsistent preread feature width")
        features = tuple(_number(v)[1] for v in values)
        ys = ([None if y is None else _number(y)[1]
               for y in _list(row["y"], grid_width, grid_width)] if labeled else None)
        out.append((device, features, ys))
    return sorted(out), width


def _feature_fit(rows):
    out = []
    for vals in zip(*rows, strict=True):
        lo, hi = min(vals), max(vals)
        scale = max(abs(lo), abs(hi))
        if lo == hi:
            out.append((lo, hi, 0.0, 0.0))
        else:
            # Bound training coordinates before averaging, even for large units.
            center = math.fsum(x / scale for x in vals) / len(vals)
            out.append((lo, hi, scale, center))
    return out


def _vector(features, stats):
    values = [1.0]
    outside = False
    for x, (lo, hi, scale, center) in zip(features, stats, strict=True):
        outside |= not lo <= x <= hi
        value = x / scale - center if scale else 0.0
        if not math.isfinite(value) or abs(value) > MAX_QUERY_SCALED:
            return None, outside
        values.append(value)
    return values, outside


def _solve_spd(gram, rhs):
    """Cholesky in the small dimension (intercept plus preread columns)."""
    n = len(rhs)
    chol = [[0.0] * n for _ in rhs]
    for i in range(n):
        for j in range(i + 1):
            delta = gram[i][j] - math.fsum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                if not math.isfinite(delta) or delta <= 0.0:
                    return None
                chol[i][j] = math.sqrt(delta)
            else:
                chol[i][j] = delta / chol[j][j]
    forward = []
    for i in range(n):
        forward.append((rhs[i] - math.fsum(chol[i][j] * forward[j] for j in range(i))) /
                       chol[i][i])
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (forward[i] - math.fsum(chol[j][i] * out[j] for j in range(i+1, n))) / chol[i][i]
    return out if all(map(math.isfinite, out)) else None


def _fit(rows, candidates, ridge):
    count = len(rows)
    stats = _feature_fit([feats for feats, _ in rows])
    design = [_vector(feats, stats)[0] for feats, _ in rows]
    current_scale = max(abs(y) for _, dev in rows for _, _, y in dev) or 1.0
    ys = [[y / current_scale for _, _, y in dev] for _, dev in rows]
    if any(y and abs(s) < MIN_SQUAREABLE_NORMALIZED
           for (_, dev), yy in zip(rows, ys, strict=True)
           for (_, _, y), s in zip(dev, yy, strict=True)):
        return None
    lo = min(v for _, dev in rows for v, _, _ in dev)
    hi = max(v for _, dev in rows for v, _, _ in dev)
    best = None
    for exact_v0, v0 in candidates:
        raw = [[_shape(v, v0) for _, v, _ in dev] for _, dev in rows]
        if any(s is None for dev in raw for s in dev):
            continue
        scale = max(abs(s) for dev in raw for s in dev)
        if not scale:
            continue
        ss = [[s / scale for s in dev] for dev in raw]
        if any(s and abs(u) < MIN_SQUAREABLE_NORMALIZED
               for rawdev, dev in zip(raw, ss, strict=True)
               for s, u in zip(rawdev, dev, strict=True)):
            continue
        diag = [math.fsum(s*s for s in dev) / len(dev) for dev in ss]
        cross = [math.fsum(s*y for s, y in zip(dev, yy, strict=True)) / len(dev)
                 for dev, yy in zip(ss, ys, strict=True)]
        mean_diag = math.fsum(diag) / count
        # Tiny signal in only the shape direction is numerically inadmissible.
        if mean_diag <= 0.0:
            continue
        amp = max(0.0, math.fsum(cross) / count / mean_diag)
        opts = [("CONSTANT", [amp])]
        if stats and any(scale_f for _, _, scale_f, _ in stats):
            n = len(stats) + 1
            gram = [[0.0] * n for _ in range(n)]
            rhs = [0.0] * n
            for i in range(n):
                rhs[i] = math.fsum(w*x[i] for w, x in zip(cross, design, strict=True)) / count
                for j in range(i+1):
                    gram[i][j] = math.fsum(w*x[i]*x[j]
                                           for w, x in zip(diag, design, strict=True)) / count
                if i:
                    gram[i][i] += ridge
            solution = _solve_spd(gram, rhs)
            if solution is not None:
                opts.append(("PREREAD_AFFINE_CLIPPED", solution))
        for kind, beta in opts:
            coefficients = ([beta[0]] * count if kind == "CONSTANT" else
                            [max(0.0, math.fsum(a*b for a, b in zip(dx, beta, strict=True)))
                             for dx in design])
            loss = math.fsum(
                math.fsum((a*s-y)**2 for s, y in zip(dev, yy, strict=True)) / len(dev)
                for a, dev, yy in zip(coefficients, ss, ys, strict=True)) / count
            objective = loss + ridge * math.fsum(b*b for b in beta[1:])
            # Frozen candidate order breaks ties by V0; constant is tried first per V0.
            if best is None or objective < best["objective"]:
                best = dict(kind=kind, beta=beta, objective=objective, loss=loss,
                            v0=v0, exact_v0=exact_v0, shape_scale=scale,
                            current_scale=current_scale, support=(lo, hi), stats=stats)
    return best


def predict(plan, train, queries):
    _fields(plan, "grid v0_volts min_devices amplitude_ridge")
    grid = []
    groups = defaultdict(list)
    for i, row in enumerate(_list(plan["grid"], 1, MAX_GRID)):
        _fields(row, "branch voltage")
        b, (exact, approx) = _id(row["branch"]), _number(row["voltage"])
        grid.append((b, exact, approx))
        groups[b].append((i, exact, approx))
    if len({(b, approx) for b, _, approx in grid}) != len(grid):
        raise ValueError("duplicate or floating-collapsed branch/voltage")
    v0s = [_number(x) for x in _list(plan["v0_volts"], 1, MAX_CANDIDATES)]
    if any(x <= 0.0 for _, x in v0s) or len({x for _, x in v0s}) != len(v0s):
        raise ValueError("require positive distinct candidate V0")
    min_devices = plan["min_devices"]
    if type(min_devices) is not int or not 2 <= min_devices <= MAX_DEVICES:
        raise ValueError("require at least two training devices per branch")
    ridge = _number(plan["amplitude_ridge"])[1]
    if not 1e-8 <= ridge <= 1e2:
        raise ValueError("amplitude ridge outside [1e-8, 100]")
    train_rows, width = _rows(train, len(grid), True)
    query_rows, _ = _rows(queries, len(grid), False, width)
    if {a[0] for a in train_rows} & {a[0] for a in query_rows}:
        raise ValueError("training/query canonical device overlap")
    if len(train_rows) * len(v0s) * (len(grid) + (width+1)**2 * len(groups)) > MAX_WORK:
        raise ValueError("pooled sinh fitting budget exceeded")

    fits, details = {}, []
    for branch, coords in sorted(groups.items()):
        rows = []
        for _, feats, observed in train_rows:
            matched = [(v, vf, observed[i]) for i, v, vf in coords if observed[i] is not None]
            if matched:
                rows.append((feats, matched))
        fit = _fit(rows, v0s, ridge) if len(rows) >= min_devices else None
        fits[branch] = fit
        entry = dict(branch=branch, devices=len(rows), status="TRAINED" if fit else
                     "INSUFFICIENT_TRAINING_DEVICES" if len(rows) < min_devices else
                     "NO_REPRESENTABLE_TRAINING_SHAPE")
        if fit:
            entry.update(amplitude_model=fit["kind"], v0_volts=str(fit["exact_v0"]),
                         normalized_train_macro_mse=fit["loss"], selection_objective=fit["objective"],
                         observed_voltage_range_volts=[str(x) for x in fit["support"]])
        details.append(entry)

    out = []
    for device, features, _ in query_rows:
        amps = {}
        for branch, fit in fits.items():
            if fit:
                x, outside = _vector(features, fit["stats"])
                beta = fit["beta"]
                amp = (beta[0] if fit["kind"] == "CONSTANT" else
                       None if x is None else
                       max(0.0, math.fsum(a*b for a, b in zip(x, beta, strict=True))))
                amps[branch] = amp, outside
        curve, statuses, extrap = [], [], []
        for b, exact, v in grid:
            fit, pred = fits[b], None
            if not fit:
                status, outside = "NO_TRAINING_MODEL", None
            else:
                amp, outside = amps[b]
                if not fit["support"][0] <= exact <= fit["support"][1]:
                    status = "OUTSIDE_TRAINING_VOLTAGE_SUPPORT"
                else:
                    s = _shape(v, fit["v0"])
                    if s is None or amp is None:
                        status = "UNREPRESENTABLE_PREDICTION"
                    else:
                        q = amp * (s / fit["shape_scale"])
                        y = q * fit["current_scale"]
                        if math.isfinite(y) and ((not amp or not s) or y):
                            pred, status = y, "PREDICTED"
                        else:
                            status = "UNREPRESENTABLE_PREDICTION"
            curve.append(pred)
            statuses.append(status)
            extrap.append(outside)
        out.append(dict(device_id=device, curve=curve, status=statuses,
                        preread_outside_marginal_training_range=extrap))
    return dict(scope="POOLED_STATIC_SIGNED_SINH_TRAINING_ONLY", units={"voltage": "V", "current": "A"},
                grid=[dict(branch=b, voltage=str(v)) for b, v, _ in grid], models=details, curves=out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "train", "query"):
        parser.add_argument("--"+name, required=True)
        parser.add_argument("--"+name+"-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = predict(*(_read(getattr(args, name), getattr(args, name+"_sha256"))
                           for name in ("plan", "train", "query")))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"pooled signed-sinh baseline rejected: {exc}\n")


if __name__ == "__main__":
    main()
