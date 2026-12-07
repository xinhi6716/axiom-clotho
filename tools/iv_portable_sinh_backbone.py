"""Fitted-only pooled signed-sinh backbone, with no fit at forecast time.

State contains model coefficients, fitted extrema and normalizers, not
training identities, rows, observations, or an anonymity guarantee. The
caller must establish train/query separation before forecasting; identifiers
of training devices are deliberately not retained.
"""
from collections import defaultdict
from fractions import Fraction
import json
import math
import re

if __package__:
    from .predict_curve_pooled_sinh import (
        MAX_CANDIDATES, MAX_DEVICES, MAX_FEATURES, MAX_GRID, MAX_WORK,
        _fields, _fit, _id, _list, _number, _rows, _shape, _vector,
    )
else:
    from predict_curve_pooled_sinh import (
        MAX_CANDIDATES, MAX_DEVICES, MAX_FEATURES, MAX_GRID, MAX_WORK,
        _fields, _fit, _id, _list, _number, _rows, _shape, _vector,
    )

SCHEMA = "clotho.iv_portable_sinh_backbone.v1"
MAX_STATE_BYTES = 512_000


def _grid(rows, *, portable=False):
    grid, groups, used = [], defaultdict(list), set()
    for i, row in enumerate(_list(rows, 1, MAX_GRID)):
        _fields(row, "branch voltage")
        b = _id(row["branch"])
        exact, approx = (_canonical_fraction if portable else _number)(row["voltage"])
        if (b, approx) in used:
            raise ValueError("duplicate or floating-collapsed branch/voltage")
        used.add((b, approx))
        grid.append((b, exact, approx))
        groups[b].append((i, exact, approx))
    return grid, groups


def _json_grid(grid):
    return [dict(branch=b, voltage=str(v)) for b,v,_ in grid]


def fit_backbone(plan, train):
    """Fit using the same train-only objective as the pooled signed-sinh arm."""
    _fields(plan, "grid v0_volts min_devices amplitude_ridge")
    grid, groups = _grid(plan["grid"])
    v0s = [_number(x) for x in _list(plan["v0_volts"], 1, MAX_CANDIDATES)]
    if any(x <= 0 for _, x in v0s) or len({x for _, x in v0s}) != len(v0s):
        raise ValueError("require positive distinct candidate V0")
    need = plan["min_devices"]
    if type(need) is not int or not 2 <= need <= MAX_DEVICES:
        raise ValueError("require at least two training devices per branch")
    ridge = _number(plan["amplitude_ridge"])[1]
    if not 1e-8 <= ridge <= 1e2:
        raise ValueError("amplitude ridge outside [1e-8, 100]")
    rows, width = _rows(train, len(grid), True)
    if len(rows)*len(v0s)*(len(grid)+(width+1)**2*len(groups)) > MAX_WORK:
        raise ValueError("pooled sinh fitting budget exceeded")

    result = []
    for b, coords in groups.items():
        matched = [(f, [(v, approx, y[i]) for i,v,approx in coords if y[i] is not None])
                   for _, f, y in rows]
        matched = [(f, v) for f,v in matched if v]
        model = _fit(matched, v0s, ridge) if len(matched) >= need else None
        fit = None
        if model is not None:
            fit = dict(kind=model["kind"], beta=model["beta"], v0_volts=str(model["exact_v0"]),
                       shape_scale=model["shape_scale"], current_scale=model["current_scale"],
                       support=[str(v) for v in model["support"]],
                       feature_stats=[dict(zip(("lo", "hi", "scale", "center"), f, strict=True))
                                      for f in model["stats"]])
        result.append(dict(branch=b, fit=fit))
    return validate_backbone(dict(schema_version=SCHEMA, feature_count=width,
                                  grid=_json_grid(grid), branches=result))


def _finite(value):
    if type(value) not in (int, float):
        raise ValueError("expected finite numeric fitted parameter")
    try:
        x = float(value)
    except OverflowError as e:
        raise ValueError("nonrepresentable fitted number") from e
    if not math.isfinite(x) or x != value:
        raise ValueError("nonrepresentable fitted number")
    return x


def _canonical_fraction(value):
    if (type(value) is not str or not 1 <= len(value) <= 820
            or not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value)):
        raise ValueError("expected bounded canonical voltage fraction")
    try:
        v = Fraction(value)
        w = float(v)
    except (ArithmeticError, ValueError) as e:
        raise ValueError("invalid voltage fraction") from e
    if str(v) != value or not math.isfinite(w) or v and not w:
        raise ValueError("voltage fraction is not canonical or representable")
    return v,w


def _parsed(state):
    _fields(state, "schema_version feature_count grid branches")
    width = state["feature_count"]
    if state["schema_version"] != SCHEMA or type(width) is not int or not 0 <= width <= MAX_FEATURES:
        raise ValueError("invalid backbone schema or feature count")
    grid, groups = _grid(state["grid"], portable=True)
    branches = _list(state["branches"], len(groups), len(groups))
    fits = {}
    for entry,b in zip(branches, groups, strict=True):
        _fields(entry, "branch fit")
        if entry["branch"] != b:
            raise ValueError("fitted branches do not exactly follow grid order")
        fit = entry["fit"]
        fits[b] = None
        if fit is None:
            continue
        _fields(fit, "kind beta v0_volts shape_scale current_scale support feature_stats")
        kind = fit["kind"]
        if type(kind) is not str or kind not in ("CONSTANT", "PREREAD_AFFINE_CLIPPED"):
            raise ValueError("unknown amplitude model")
        n = 1 if kind == "CONSTANT" else width + 1
        beta = [_finite(x) for x in _list(fit["beta"], n, n)]
        v0 = _canonical_fraction(fit["v0_volts"])[1]
        shape_scale, current_scale = map(_finite, [fit["shape_scale"], fit["current_scale"]])
        if v0 <= 0 or shape_scale <= 0 or current_scale <= 0 or kind == "CONSTANT" and beta[0] < 0:
            raise ValueError("invalid fitted signed-sinh scale or amplitude")
        lo, hi = [_canonical_fraction(x)[0] for x in _list(fit["support"], 2, 2)]
        volts = {v for _,v,_ in groups[b]}
        if lo > hi or lo not in volts or hi not in volts:
            raise ValueError("fitted voltage bounds do not occur on the branch grid")
        stats = []
        for item in _list(fit["feature_stats"], width, width):
            _fields(item, "lo hi scale center")
            start, stop, scale, center = (_finite(item[k]) for k in ("lo","hi","scale","center"))
            if (start > stop or
                    (start == stop and (scale != 0 or center != 0)) or
                    (start < stop and (scale != max(abs(start), abs(stop)) or
                                       not -1 <= center <= 1))):
                raise ValueError("invalid fitted feature scaler")
            stats.append((start, stop, scale, center))
        if kind != "CONSTANT" and not any(scale for _,_,scale,_ in stats):
            raise ValueError("affine model requires a varying feature")
        fits[b] = dict(kind=kind,beta=beta,v0=v0,shape_scale=shape_scale,
                       current_scale=current_scale,support=(lo,hi),stats=stats)
    return grid, fits, width


def validate_backbone(state):
    """Validate an already JSON-decoded state, raising ValueError on bad schema."""
    _parsed(state)
    return state


def load_backbone(raw):
    """Deserialize bounded JSON; reject repeated fields before validation."""
    def fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate fitted backbone field")
        return result

    def invalid(_):
        raise ValueError("invalid fitted JSON number")

    if type(raw) is not bytes or not 0 < len(raw) <= MAX_STATE_BYTES:
        raise ValueError("expected bounded fitted backbone bytes")
    try:
        return validate_backbone(json.loads(raw.decode("utf-8"), object_pairs_hook=fields,
                                            parse_constant=invalid))
    except RecursionError as e:
        raise ValueError("invalid fitted backbone nesting") from e


def forecast_backbone(state, queries):
    """Compute pooled static backbone curves from fitted state and label-free input."""
    grid, fits, width = _parsed(state)
    rows, _ = _rows(queries, len(grid), False, width)
    if len(rows)*len(grid) > MAX_WORK:
        raise ValueError("pooled sinh forecast budget exceeded")
    curves = []
    for d,features,_ in rows:
        amplitudes = {}
        for b,fit in fits.items():
            if fit is not None:
                x, outside = _vector(features,fit["stats"])
                beta = fit["beta"]
                try:
                    amp = (beta[0] if fit["kind"] == "CONSTANT" else None if x is None else
                           max(0.0, math.fsum(a*b for a,b in zip(x,beta,strict=True))))
                    if amp is not None and not math.isfinite(amp):
                        amp = None
                except (ArithmeticError, ValueError):
                    amp = None
                amplitudes[b] = amp,outside
        curve, statuses, extrap = [], [], []
        for b, v, approx in grid:
            fit, pred = fits[b], None
            outside = None
            if fit is None:
                status = "NO_TRAINING_MODEL"
            else:
                amp, outside = amplitudes[b]
                if not fit["support"][0] <= v <= fit["support"][1]:
                    status = "OUTSIDE_TRAINING_VOLTAGE_SUPPORT"
                else:
                    s = _shape(approx, fit["v0"])
                    status = "UNREPRESENTABLE_PREDICTION"
                    if s is not None and amp is not None:
                        y = (amp * (s / fit["shape_scale"])) * fit["current_scale"]
                        if math.isfinite(y) and ((not amp or not s) or y):
                            pred, status = y, "PREDICTED"
            curve.append(pred)
            statuses.append(status)
            extrap.append(outside)
        curves.append(dict(device_id=d,curve=curve,status=statuses,
                           preread_outside_marginal_training_range=extrap))
    return dict(scope="PORTABLE_POOLED_STATIC_SIGNED_SINH", units={"voltage":"V","current":"A"},
                grid=_json_grid(grid), curves=curves)
