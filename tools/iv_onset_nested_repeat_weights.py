"""Group -> physical device -> informative repeat weighting for onset fits.

The preread Gaussian kernel modifies the nested base weights globally.
This is a conditional training smoother, not a repeat-independence model.
An entire enrolled group without any informative path prevents a fit; an
entirely unknown device contributes no likelihood or relative group weight.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import math

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num

_FIELDS = {"device_id", "group_id", "repeat_id", "feature", "ordinal", "possible_bins"}
_SETTINGS = {"geometry_bandwidth", "ordinal_bandwidth"}
_FLOOR = 1e-300


def _ordinal(x):
    if type(x) is not int or not 1 <= x <= 2**53:
        raise ValueError("expected one positive bounded planned repeat ordinal")
    return x


def validate_repeat_rows(rows):
    """Validate the immutable row contract; leave actual bin range to the fitter."""
    if type(rows) is not list or not 1 <= len(rows) <= 4096:
        raise ValueError("expected a bounded nonempty repeat training roster")
    owners = {}
    repeat_ids, repeat_ordinals = defaultdict(set), defaultdict(set)
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected repeat training fields")
        d, g, r = (row[k] for k in ("device_id", "group_id", "repeat_id"))
        if not all(_canonical(x) for x in (d, g, r)):
            raise ValueError("expected canonical repeat, physical-device and group IDs")
        x = _num(row["feature"])
        j = _ordinal(row["ordinal"])
        if owners.setdefault(d, (g, x)) != (g, x):
            raise ValueError("physical-device group and preread must stay constant")
        if r in repeat_ids[d] or j in repeat_ordinals[d]:
            raise ValueError("duplicate ID or ordinal within one physical device")
        repeat_ids[d].add(r)
        repeat_ordinals[d].add(j)
        s = row["possible_bins"]
        if s is not None and (type(s) is not list or not s):
            raise ValueError("possible_bins must be a nonempty list or explicit null")
    return rows


def validate_repeat_weight_settings(settings):
    if type(settings) is not dict or settings.keys() != _SETTINGS:
        raise ValueError("unexpected repeat weight settings")
    result = {k: (None if v is None else _num(v)) for k, v in settings.items()}
    if any(v is not None and v <= 0 for v in result.values()):
        raise ValueError("kernel bandwidths must be positive if enabled")
    return result


def fit_repeat_weights(rows, feature, ordinal, settings):
    """Return positive row-aligned weights normalized to one, or None on HOLD.

    Explicit null observations are kept aligned but receive only a tiny
    numerical floor; the interval fitter excludes them from the objective.
    Normalize an all-bins possible set to null before calling if it is
    uninformative for the frozen design. Otherwise only explicit null is
    recognized as unknown by this function, which has no bin-count input.
    """
    validate_repeat_rows(rows)
    settings = validate_repeat_weight_settings(settings)
    x, j = Fraction(_num(feature)), _ordinal(ordinal)
    gx, gj = (settings[k] for k in ("geometry_bandwidth", "ordinal_bandwidth"))
    hx = None if gx is None else 2 * Fraction(gx) ** 2
    hj = None if gj is None else 2 * Fraction(gj) ** 2

    sizes = Counter(r["device_id"] for r in rows if r["possible_bins"] is not None)
    memberships = defaultdict(set)
    for r in rows:
        if r["device_id"] in sizes:
            memberships[r["group_id"]].add(r["device_id"])
    if memberships.keys() != {r["group_id"] for r in rows}:
        return None
    losses = []
    for r in rows:
        if r["possible_bins"] is None:
            losses.append(None)
        else:
            a = 0 if hx is None else (Fraction(r["feature"]) - x) ** 2 / hx
            b = 0 if hj is None else Fraction((r["ordinal"] - j) ** 2) / hj
            losses.append(a + b)
    origin = min(v for v in losses if v is not None)
    mass = []
    for loss, r in zip(losses, rows, strict=True):
        if loss is None or loss - origin > 700:
            mass.append(_FLOOR)
            continue
        base_denominator = len(memberships[r["group_id"]]) * sizes[r["device_id"]]
        mass.append(max(_FLOOR, math.exp(-float(loss - origin)) / base_denominator))
    norm = math.fsum(mass)
    return [w / norm for w in mass]
