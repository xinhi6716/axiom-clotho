"""Map preread device features to residual curve-shape coefficients.

Every fitted group has equal total squared-loss weight, irrespective of its
device count; the devices of that group share its weight equally. The intercept
is unpenalized; ridge shrinks the slopes in training-standardized coordinates.
The detached map stores fitted numbers, not rows or identities. This is a
conditional-mean prior, not a support certificate or a privacy guarantee.
"""

from collections import Counter
import math


MAX_ROWS = 8192
MAX_WIDTH = 256
_ROW = {"device_id", "group_id", "features", "coefficients"}
_MODEL = {"feature_means", "feature_scales", "coefficient_intercept", "coefficient_slopes"}


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("expected a finite binary64 number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("number exceeds binary64 range") from exc
    if not math.isfinite(result) or (type(value) is int and int(result) != value):
        raise ValueError("expected a finite exactly representable binary64 number")
    return result


def _vector(values, size=None):
    if (type(values) is not list or not 1 <= len(values) <= MAX_WIDTH
            or (size is not None and len(values) != size)):
        raise ValueError("unexpected shape-map vector width")
    return [_number(value) for value in values]


def _identity(value):
    if (type(value) is not str or not 1 <= len(value) <= 256 or not value.isprintable()
            or value.strip() != value):
        raise ValueError("expected a resolved device or process group identifier")
    return value


def validate_shape_map(model):
    """Validate fitted state; it contains no raw observations or row identifiers."""
    if type(model) is not dict or model.keys() != _MODEL:
        raise ValueError("unexpected shape-map model fields")
    means = _vector(model["feature_means"])
    scales = _vector(model["feature_scales"], len(means))
    intercept = _vector(model["coefficient_intercept"])
    slopes = model["coefficient_slopes"]
    if type(slopes) is not list or len(slopes) != len(intercept) or min(scales) <= 0:
        raise ValueError("inconsistent shape-map output width or feature scales")
    for row in slopes:
        _vector(row, len(means))
    return model


def fit_shape_map(rows, penalty):
    """Fit a group-balanced, multioutput ridge coefficient map once."""
    import numpy as np

    penalty = _number(penalty)
    if not 0 < penalty:
        raise ValueError("shape-map ridge penalty must be positive")
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty shape-map rows")
    checked, devices = [], set()
    nx = ny = None
    for row in rows:
        if type(row) is not dict or row.keys() != _ROW:
            raise ValueError("unexpected shape-map training row fields")
        device = _identity(row["device_id"])
        group = _identity(row["group_id"])
        if device in devices:
            raise ValueError("a physical device can occur only once")
        devices.add(device)
        x = _vector(row["features"], nx)
        y = _vector(row["coefficients"], ny)
        nx, ny = len(x), len(y)
        checked.append((group, device, x, y))

    # Canonical order makes permutation of enrollment rows irrelevant.
    checked.sort(key=lambda row: (row[0], row[1]))
    groups = Counter(row[0] for row in checked)
    weights = np.array([1 / (len(groups) * groups[row[0]]) for row in checked])
    x = np.array([row[2] for row in checked])
    y = np.array([row[3] for row in checked])

    def weighted_mean(values, bounds):
        # Averaging in a bounded coordinate avoids squaring/multiplying large inputs.
        normalized = values / bounds
        return bounds * np.clip(np.average(normalized, axis=0, weights=weights),
                                np.min(normalized, axis=0), np.max(normalized, axis=0))

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            constant = np.all(x == x[0], axis=0)
            xlimit = np.max(np.abs(x), axis=0)
            means = weighted_mean(x, np.where(xlimit > 0, xlimit, 1))
            means[constant] = x[0, constant]
            d = x - means
            mag = np.max(np.abs(d), axis=0)
            u = d / np.where(mag > 0, mag, 1)
            rms = np.sqrt(np.average(u ** 2, axis=0, weights=weights))
            # An all-constant feature contributes exactly zero; any varying
            # coordinate too small to save a positive scale is rejected.
            scales = np.where(constant, 1, mag * rms)
            if np.any(scales <= 0):
                raise ValueError("feature scale cannot be represented")
            z = d / scales
            ylim = np.max(np.abs(y), axis=0)
            intercept = weighted_mean(y, np.where(ylim > 0, ylim, 1))
            constant_output = np.all(y == y[0], axis=0)
            intercept[constant_output] = y[0, constant_output]
            y_centered = y - intercept
            w = np.sqrt(weights)[:, None]
            a = np.vstack((w * z, math.sqrt(penalty) * np.eye(nx)))
            b = np.vstack((w * y_centered, np.zeros((nx, ny))))
            # The augmented design avoids explicit formation of X' W X.
            # Reject rank loss through solved precision instead of silently
            # dropping requested feature directions.
            slopes, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("shape-map fit is out of numeric range or failed to converge") from exc
    if rank != nx:
        raise ValueError("shape-map augmented ridge system is numerically rank deficient")
    slopes[constant] = 0.0
    slopes[:, constant_output] = 0.0
    return validate_shape_map({
        "feature_means": means.tolist(),
        "feature_scales": scales.tolist(),
        "coefficient_intercept": intercept.tolist(),
        "coefficient_slopes": slopes.T.tolist(),
    })


def predict_shape_map(model, features):
    """Predict signed shape coefficients using only the fitted map."""
    validate_shape_map(model)
    means = model["feature_means"]
    features = _vector(features, len(means))
    z = [(f - mean) / scale
         for f, mean, scale in zip(features, means, model["feature_scales"], strict=True)]
    if not all(map(math.isfinite, z)):
        raise ValueError("standardized preread query is outside binary64 range")
    try:
        out = [math.fsum([bias, *(a * x for a, x in zip(slopes, z, strict=True))])
               for bias, slopes in zip(model["coefficient_intercept"],
                                       model["coefficient_slopes"], strict=True)]
    except (ValueError, OverflowError) as exc:
        raise ValueError("shape-map prediction is outside binary64 range") from exc
    if not all(map(math.isfinite, out)):
        raise ValueError("shape-map prediction is outside binary64 range")
    return out
