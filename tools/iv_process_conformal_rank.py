"""Select one simultaneous I–V band radius per exchangeable process scope.

Use one nonnegative maximum score per declared calibration group, not one per
knot/device. Split-conformal rank k = ceil((m + 1) * (1 - alpha)) is exact and
1-based. An unknown group maximum stays in the roster and is ranked as +inf:
it cannot narrow the radius compared with any finite completion. A finite
radius conditionally on a frozen predictor/modulation provides the usual
*marginal* simultaneous fixed-grid statement only when whole calibration and
target groups are exchangeable. Code cannot establish that assumption.

The caller is responsible for verifying the full declared process roster and
binding this report to the exact source scores. validate_radius checks only
schema and internal rank/status consistency, not witness provenance or the
numeric radius against unpublished observations.
"""
import math

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .iv_group_band_design import alpha_fraction
else:
    from build_predictive_iv_folds import _canonical
    from iv_group_band_design import alpha_fraction

MAX_GROUPS = 4096
_FIELDS = {"status", "radius", "calibration_groups", "rank",
           "unknown_groups", "alpha"}


def _rank(m, alpha):
    index = (m + 1) * (1 - alpha_fraction(alpha))
    return (index.numerator + index.denominator - 1) // index.denominator


def _score(value):
    if type(value) not in (int, float) or value < 0:
        raise ValueError("expected nonnegative finite binary64 score or explicit null")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError("score outside binary64 range") from exc
    if not math.isfinite(x) or x != value:
        raise ValueError("expected nonnegative exactly representable finite binary64 score")
    return 0.0 if x == 0 else x


def _status(m, k, unknown):
    if k > m:
        return "HOLD_INSUFFICIENT_GROUPS"
    if k > m - unknown:
        return "HOLD_UNKNOWN_RANK"
    return "FINITE_GROUP_RADIUS"


def process_radius(alpha, scores):
    """Return exact ordered group radius; null observations stand for infinity."""
    if type(scores) is not list or not 1 <= len(scores) <= MAX_GROUPS:
        raise ValueError("expected bounded nonempty calibration group roster")
    m = len(scores)
    k = _rank(m, alpha)
    seen, finite = set(), []
    for row in scores:
        if type(row) is not dict or row.keys() != {"group_id", "score"}:
            raise ValueError("expected exactly group_id and score")
        group = row["group_id"]
        if not _canonical(group) or group in seen:
            raise ValueError("expected distinct resolved canonical calibration group IDs")
        seen.add(group)
        if row["score"] is not None:
            finite.append(_score(row["score"]))
    unknown = m - len(finite)
    status = _status(m, k, unknown)
    return {"status": status,
            "radius": sorted(finite)[k - 1] if status == "FINITE_GROUP_RADIUS" else None,
            "calibration_groups": m, "rank": k, "unknown_groups": unknown, "alpha": alpha}


def validate_radius(report):
    """Validate exact schema and rank consistency; return the original report."""
    if type(report) is not dict or report.keys() != _FIELDS:
        raise ValueError("unexpected process radius fields")
    m, k, unknown = (report[key] for key in ("calibration_groups", "rank", "unknown_groups"))
    if (type(m) is not int or not 1 <= m <= MAX_GROUPS or
            type(k) is not int or type(unknown) is not int or not 0 <= unknown <= m):
        raise ValueError("invalid calibration counts or rank")
    if k != _rank(m, report["alpha"]) or report["status"] != _status(m, k, unknown):
        raise ValueError("radius status or rank inconsistent with alpha and complete enrollment")
    if report["status"] == "FINITE_GROUP_RADIUS":
        _score(report["radius"])
    elif report["radius"] is not None:
        raise ValueError("unavailable rank must have null radius")
    return report
