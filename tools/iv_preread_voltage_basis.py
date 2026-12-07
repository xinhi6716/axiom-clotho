"""Frozen, outcome-free signed voltage designs for portable native Ridge.

Degree 1 uses normalized voltage, common pre-read covariate main effects and
branch intercept deviations. Degree 3 nests that same-input baseline and adds
branch-dependent linear/cubic conduction shapes and their interactions with
pre-read covariates. These are empirical response features, not a compact
switching law; recipe/device values must already be authorized pre-read data.

Branch order and voltage scale are design inputs frozen before fitting, used
unchanged at inference. The first branch is the reference. No scaling is
estimated in this module and a voltage beyond the declared range is rejected,
not clipped or implicitly treated as measured support.
"""
import math
import re


MAX_COLUMNS = 100  # Native Ridge input cap.
MAX_BRANCHES = 16
BRANCH_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")


def _schema(feature_count, degree, branches):
    if type(feature_count) is not int or not 0 <= feature_count < MAX_COLUMNS:
        raise ValueError("invalid pre-read feature count")
    if type(degree) is not int or degree not in (1, 3):
        raise ValueError("degree must be 1 (additive) or 3 (interaction)")
    if type(branches) not in (list, tuple) or not 1 <= len(branches) <= MAX_BRANCHES:
        raise ValueError("invalid frozen branch list")
    if any(type(b) is not str or not BRANCH_ID.fullmatch(b) for b in branches):
        raise ValueError("invalid branch identifier")
    if len(set(branches)) != len(branches):
        raise ValueError("duplicate branch in frozen branch list")
    b = len(branches)
    width = b + feature_count
    if degree == 3:
        width += (b - 1) + b + 2 * b * feature_count
    if width > MAX_COLUMNS:
        raise ValueError("design exceeds native Ridge column budget")


def columns(feature_count, degree, branches):
    """Return deterministic native CSV column names for a frozen design.

    Numbered branch and covariate slots match the stated input order. Persist
    the ordered branch and covariate specification alongside fitted state.
    """
    _schema(feature_count, degree, branches)
    names = ["v_norm"]
    names.extend(f"pre_{j}" for j in range(feature_count))
    names.extend(f"b_{i}" for i in range(1, len(branches)))
    if degree == 3:
        names.extend(f"b_{i}_v" for i in range(1, len(branches)))
        names.extend(f"b_{i}_v3" for i in range(len(branches)))
        for i in range(len(branches)):
            for power in ("v", "v3"):
                names.extend(f"b_{i}_{power}_pre_{j}" for j in range(feature_count))
    return names


def _finite(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds the floating-point range") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def encode_row(voltage_v, branch_id, features, voltage_scale_v, degree, branches):
    """Encode one fit/query row using only signed voltage and pre-read inputs."""
    if type(features) not in (list, tuple):
        raise ValueError("pre-read features must be an ordered numeric vector")
    _schema(len(features), degree, branches)
    if type(branch_id) is not str or branch_id not in branches:
        raise ValueError("unknown branch in frozen design")
    ordinal = branches.index(branch_id)
    scale = _finite(voltage_scale_v, "voltage scale")
    voltage = _finite(voltage_v, "voltage")
    if scale <= 0 or abs(voltage) > scale:
        raise ValueError("voltage outside declared signed voltage domain")
    x = voltage / scale if voltage else 0.0
    if voltage and not x:
        raise ValueError("normalized voltage underflow")
    z = [_finite(f, "pre-read feature") for f in features]
    row = [x, *z]
    row.extend(float(i == ordinal) for i in range(1, len(branches)))
    if degree == 3:
        cube = x * x * x
        row.extend(x if i == ordinal else 0.0 for i in range(1, len(branches)))
        row.extend(cube if i == ordinal else 0.0 for i in range(len(branches)))
        for i in range(len(branches)):
            if i == ordinal:
                row.extend(x * f for f in z)
                row.extend(cube * f for f in z)
            else:
                row.extend([0.0] * (2 * len(z)))
    return row
