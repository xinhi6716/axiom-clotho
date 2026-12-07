"""Evaluate signed I–V bands against independently certified closed enclosures.

At each frozen knot, set inclusion proves coverage; disjointness proves a miss;
partial intersection (including a single shared endpoint) or missing truth is
unresolved. The results are bounds on realized finite coverage among enrolled
groups, not an assurance about the measurement enclosure or future coverage.
"""
from collections import defaultdict

if __package__:
    from .evaluate_iv_process_bands import BAND, _number, _optional, _rows, evaluate
    from .iv_current_enclosures import index_enclosures
    from .iv_group_band_design import role_devices, validate_plan
else:
    from evaluate_iv_process_bands import BAND, _number, _optional, _rows, evaluate
    from iv_current_enclosures import index_enclosures
    from iv_group_band_design import role_devices, validate_plan


def evaluate_enclosures(plan, bands, truth):
    """Return whole-group identified bounds from sparse signed SI intervals.

    Reuse the point scorer's issuance validation and aggregation with truth
    witnesses only where the enclosure logically fixes the outcome. Witnesses
    are never returned as physical currents. Partial overlaps are not imputed.
    """
    validate_plan(plan)
    owners = role_devices(plan, "target")
    coords = [(row["branch_id"], _number(row["voltage_v"])) for row in plan["grid"]]
    expected = {(device, branch, voltage)
                for device in owners for branch, voltage in coords}
    observed = index_enclosures(truth, expected)
    issued = _rows(bands, expected, BAND, "band")
    if issued.keys() != expected:
        raise ValueError("every target knot requires an explicit issuance row")
    witnesses = []
    diagnostics = defaultdict(lambda: dict(finite_truth_enclosures=0,
                                          overlapping_truth_enclosures_in_finite_band=0,
                                          missing_truth_enclosures_in_finite_band=0))
    for key, row in issued.items():
        device, branch, voltage = key
        counts = diagnostics[owners[device]]
        interval = observed.get(key)
        low, high = _optional(row["lower_a"]), _optional(row["upper_a"])
        if interval is not None:
            counts["finite_truth_enclosures"] += 1
        if low is None or high is None:
            continue
        if interval is None:
            counts["missing_truth_enclosures_in_finite_band"] += 1
            continue
        truth_low, truth_high = interval
        if low <= truth_low and truth_high <= high:
            point = truth_low  # Every admissible value is inside.
        elif truth_high < low:
            point = truth_high  # Every admissible value is below.
        elif high < truth_low:
            point = truth_low  # Every admissible value is above.
        else:
            counts["overlapping_truth_enclosures_in_finite_band"] += 1
            continue
        witnesses.append(dict(device_id=device, branch_id=branch,
                              voltage_v=voltage, current_a=point))
    out = evaluate(plan, bands, witnesses)
    out["scope"] = "FIXED_GRID_FINITE_WHOLE_PROCESS_BANDS_WITH_TRUTH_ENCLOSURES"
    for group in out["groups"]:
        group.update(diagnostics[group["group_id"]])
        group["decisive_knots_in_finite_band"] = group.pop("observed_knots_in_finite_band")
    snapshot = out.pop("knotwise_descriptive")
    out["knotwise_descriptive"] = {
        "planned": snapshot["planned"], "finite": snapshot["finite"],
        "finite_truth_enclosures": sum(g["finite_truth_enclosures"] for g in out["groups"]),
        "decisive_truth_in_finite_band": snapshot["observed_and_finite"],
        "certainly_covered": snapshot["covered"],
        "certainly_missed": snapshot["observed_and_finite"] - snapshot["covered"],
        "partial_overlap_in_finite_band": sum(
            g["overlapping_truth_enclosures_in_finite_band"] for g in out["groups"]),
        "missing_truth_in_finite_band": sum(
            g["missing_truth_enclosures_in_finite_band"] for g in out["groups"]),
    }
    return out
