"""Bracket the exact complete-data conformal radius with group score intervals.

The order statistic is nondecreasing in each group score. Its value at the
lower endpoints is a diagnostic bound; the upper endpoint order statistic
alone can be used for conservative band issuance. A missing upper bound is
positive infinity, not permission to drop the group. The result assumes valid
enclosures of the same frozen outcomes; this module verifies numeric and
structural consistency, not instrument provenance or exchangeability.
"""

if __package__:
    from .iv_group_band_design import alpha_fraction
    from .iv_process_conformal_rank import MAX_GROUPS, _score, process_radius, validate_radius
else:
    from iv_group_band_design import alpha_fraction
    from iv_process_conformal_rank import MAX_GROUPS, _score, process_radius, validate_radius


def enclosure_radius(alpha, scores):
    """Rank the lower and upper group-score endpoints with the same exact k."""
    if type(scores) is not list or not 1 <= len(scores) <= MAX_GROUPS:
        raise ValueError("expected bounded nonempty calibration enclosure roster")
    lower, upper = [], []
    for row in scores:
        if type(row) is not dict or row.keys() != {"group_id", "lower_score", "upper_score"}:
            raise ValueError("expected exactly group_id, lower_score and upper_score")
        lo = _score(row["lower_score"])
        hi = row["upper_score"]
        if hi is not None:
            hi = _score(hi)
            if lo > hi:
                raise ValueError("group lower score exceeds its upper score")
        group = row["group_id"]
        lower.append({"group_id": group, "score": lo})
        upper.append({"group_id": group, "score": hi})
    return validate_enclosure_radius({
        "lower_radius": process_radius(alpha, lower),
        "upper_radius": process_radius(alpha, upper),
    })


def validate_enclosure_radius(report):
    """Check consistent paired rank reports; this does not rederive the scores."""
    if type(report) is not dict or report.keys() != {"lower_radius", "upper_radius"}:
        raise ValueError("unexpected process enclosure radius fields")
    lower = validate_radius(report["lower_radius"])
    upper = validate_radius(report["upper_radius"])
    if (lower["unknown_groups"] != 0
            or lower["calibration_groups"] != upper["calibration_groups"]
            or lower["rank"] != upper["rank"]
            or alpha_fraction(lower["alpha"]) != alpha_fraction(upper["alpha"])):
        raise ValueError("enclosure radius sides disagree on the exact calibration rank")
    if lower["radius"] is not None and upper["radius"] is not None:
        if lower["radius"] > upper["radius"]:
            raise ValueError("lower radius exceeds upper radius")
    return report
