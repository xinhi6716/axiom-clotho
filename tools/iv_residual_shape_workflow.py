"""Fit and detach a group-balanced functional correction to a signed I–V prior.

The caller supplies point forecasts from a frozen independent backbone or
from a backbone fitted solely within each outer training fold. The shape
corrector never estimates the backbone or conditions on held RESET voltage.
Its fixed signed grid and penalties are inputs, not chosen on held outcomes.
A finite correction is a prediction, not a coverage or transport guarantee.
"""
import math

if __package__:
    from .compose_iv_physics_residual import _asinh_scaled, _num
    from .compose_iv_residual_shape import apply_shape_correction
    from .iv_residual_shape_basis import shape_basis
    from .iv_residual_shape_encoder import encode_residuals
    from .iv_residual_shape_regressor import fit_shape_map, predict_shape_map, validate_shape_map
    from .build_predictive_iv_folds import _canonical
else:
    from compose_iv_physics_residual import _asinh_scaled, _num
    from compose_iv_residual_shape import apply_shape_correction
    from iv_residual_shape_basis import shape_basis
    from iv_residual_shape_encoder import encode_residuals
    from iv_residual_shape_regressor import fit_shape_map, predict_shape_map, validate_shape_map
    from build_predictive_iv_folds import _canonical

SCHEMA = "clotho.iv_residual_shape.v1"
SETTINGS = {"degree", "encoding_penalty", "map_penalty", "current_scale_a", "clip_asinh"}
FIELDS = {"device_id", "group_id", "features", "baseline_a", "observed_a"}


def _settings(raw):
    if type(raw) is not dict or raw.keys() != SETTINGS:
        raise ValueError("unexpected functional residual model settings")
    degree = raw["degree"]
    if type(degree) is not int or not 1 <= degree <= 3:
        raise ValueError("expected fixed degree 1 to 3")
    settings = {k: _num(v) for k, v in raw.items() if k != "degree"}
    if any(settings[k] <= 0 for k in SETTINGS - {"degree", "clip_asinh"}):
        raise ValueError("penalties and current scale must be positive")
    if settings["clip_asinh"] < 0:
        raise ValueError("clip must be nonnegative")
    return dict(settings, degree=degree)


def _grid(raw, degree):
    if type(raw) is not list or not 1 <= len(raw) <= 1024:
        raise ValueError("expected a bounded frozen signed grid")
    basis = shape_basis(raw, degree)
    return [[b, _num(v)] for b, v in raw], basis


def _vector(raw, length=None, missing=False):
    if type(raw) is not list or not raw or (length is not None and len(raw) != length):
        raise ValueError("unexpected shape workflow vector length")
    return [None if missing and x is None else _num(x) for x in raw]


def _training(rows, n):
    if type(rows) is not list or not 1 <= len(rows) <= 4096:
        raise ValueError("expected a bounded whole-device training roster")
    feature_count = None
    clean = {}
    for row in rows:
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("unexpected shape-training row fields")
        d, g = row["device_id"], row["group_id"]
        if not _canonical(d) or not _canonical(g) or d in clean:
            raise ValueError("training requires unique physical-device names and resolved groups")
        features = _vector(row["features"], feature_count)
        if len(features) > 32:
            raise ValueError("too many preread features")
        feature_count = len(features)
        clean[d] = dict(device_id=d, group_id=g, features=features,
                        baseline_a=_vector(row["baseline_a"], n, True),
                        observed_a=_vector(row["observed_a"], n, True))
    return [clean[d] for d in sorted(clean)], feature_count


def fit_shape_workflow(grid, training, settings):
    """Return fitted state only; hold every incomplete training device intact."""
    settings = _settings(settings)
    grid, basis = _grid(grid, settings["degree"])
    rows, nfeatures = _training(training, len(grid))
    if len(rows) * len(grid) * len(basis[0]) ** 2 > 80_000_000:
        raise ValueError("functional shape fitting exceeds the deterministic work budget")
    scale = settings["current_scale_a"]
    encoded = []
    for row in rows:
        res = [None if y is None or p is None else _asinh_scaled(y, scale) - _asinh_scaled(p, scale)
               for p, y in zip(row["baseline_a"], row["observed_a"])]
        co = encode_residuals(basis, res, settings["encoding_penalty"])
        if co is not None:
            encoded.append(dict(device_id=row["device_id"], group_id=row["group_id"],
                                features=row["features"], coefficients=co))
    # Do not silently erase an entirely unobserved group from the fit. One
    # distinct group can teach a reference shape but cannot establish transfer.
    modeled = {r["group_id"] for r in encoded}
    enrolled = {r["group_id"] for r in rows}
    model = None if len(modeled) < 2 or modeled != enrolled else fit_shape_map(encoded, settings["map_penalty"])
    return dict(schema_version=SCHEMA, grid=grid, settings=settings, shape_map=model,
                feature_count=nfeatures)


def predict_shape_workflow(model, features, baseline_a):
    """Detached inference only: preread features plus the caller's baseline."""
    fields = {"schema_version", "grid", "settings", "shape_map", "feature_count"}
    if type(model) is not dict or model.keys() != fields or model["schema_version"] != SCHEMA:
        raise ValueError("unexpected fitted residual shape artifact")
    settings = _settings(model["settings"])
    grid, basis = _grid(model["grid"], settings["degree"])
    n = model["feature_count"]
    if type(n) is not int or not 1 <= n <= 32:
        raise ValueError("invalid fitted preread dimension")
    features = _vector(features, n)
    baseline_a = _vector(baseline_a, len(grid), True)
    shape_map = model["shape_map"]
    coefficients = None
    if shape_map is not None:
        validate_shape_map(shape_map)
        if (len(shape_map["feature_means"]) != n or
                len(shape_map["coefficient_intercept"]) != len(basis[0])):
            raise ValueError("fitted residual shape dimensions disagree")
        coefficients = predict_shape_map(shape_map, features)
        if not all(math.isfinite(c) for c in coefficients):
            raise ValueError("unexpected nonfinite functional correction")
    return apply_shape_correction(baseline_a, basis, coefficients, settings["current_scale_a"],
                                  settings["clip_asinh"])


def evaluate_shape_folds(grid, training, settings, axis):
    """Cross-fit held predictions for an independently frozen point prior.

    Do not use precomputed outcomes-dependent baseline fitted on the full
    roster here, even if fitted point residuals seem small. For an empirical
    same-label study build/fit both models inside each outer training fold.
    This routine returns forecasts for separate scoring, no held outcomes.
    """
    if type(axis) is not str or axis not in ("device", "group"):
        raise ValueError("expected physical device or group split axis")
    settings = _settings(settings)
    grid, _ = _grid(grid, settings["degree"])
    rows, _ = _training(training, len(grid))
    key = axis + "_id"
    ids = sorted({r[key] for r in rows})
    if len(ids) < 2:
        raise ValueError("held-axis evaluation needs at least two distinct IDs")
    if len(ids) > 64:
        raise ValueError("whole-fold reference evaluator supports up to 64 folds")
    folds = []
    for held in ids:
        fit = [r for r in rows if r[key] != held]
        model = fit_shape_workflow(grid, fit, settings)
        forecasts = [dict(device_id=r["device_id"], baseline_a=r["baseline_a"],
                          current_a=predict_shape_workflow(model, r["features"], r["baseline_a"]))
                     for r in rows if r[key] == held]
        folds.append(dict(held_id=held, forecasts=forecasts, target_devices=len(forecasts)))
    return dict(axis=axis, folds=folds)
