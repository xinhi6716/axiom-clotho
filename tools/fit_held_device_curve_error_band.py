#!/usr/bin/env python3
"""Fit a split-conformal simultaneous current band on a frozen branch/voltage grid.

Input JSON: {"alpha": "1/10", "level": "recipe-a",
"support": [[branch_id, voltage_v], ...], "calibration_devices": [device_id, ...],
"calibration_rows": [[device_id, level_id, branch_id, voltage_v, signed_residual_a_or_null], ...],
"query": {"device": device_id, "level": level_id,
          "predictions": [[branch_id, voltage_v, predicted_a_or_null], ...]}}.

Freeze the predictor, recipe level, mask (required nodes), and independent physical-
device roster before reading residuals. Use one row per declared point per device;
null is an unobserved required point, not zero. Rows for other levels may be kept in
the receipt but are never pooled. A query carries predictions only, not residuals.
Use canonical physical IDs; this tool cannot infer aliases or audit how predictions
were trained. The plan digest fingerprints the supplied plan, not a timestamp.

The score is max absolute current error over the whole declared grid per device.
The finite radius is the 1-based ceil((n+1)*(1-alpha)) ordered score. Under device-
level exchangeability within the frozen scope and a predictor fit independently of
calibration/query labels, the band has marginal simultaneous coverage for one new
device on these points. It is not conditional on features, a guarantee for a
particular device, a continuous-voltage band, or proof of exchangeability. Missing
required data or a rank above n yields HOLD without shrinking the roster or mask.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_wafer_paired_randomization import _enforce_budget
    from .evaluate_masked_curve_integral import ID, exact
else:
    from audit_paired_current_dwell import unique_fields
    from audit_wafer_paired_randomization import _enforce_budget
    from evaluate_masked_curve_integral import ID, exact

MAX_BYTES = 2_000_000
MAX_ROWS = 30_000
SCOPE = "MARGINAL_SIMULTANEOUS_FIXED_GRID_ONE_NEW_EXCHANGEABLE_DEVICE"


def fields(value, names):
    if type(value) is not dict or value.keys() != names:
        raise ValueError("unexpected curve band fields")


def identifier(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("invalid identifier")
    return value


def rows(value, maximum, width=None, minimum=0):
    if type(value) is not list or not minimum <= len(value) <= maximum:
        raise ValueError("expected bounded row list")
    if width is not None and any(type(row) is not list or len(row) != width for row in value):
        raise ValueError("unexpected curve band row width")
    return value


def point(branch, voltage):
    return identifier(branch), exact(voltage)


def maybe_exact(value):
    return None if value is None else exact(value)


def evaluate(payload):
    fields(payload, {"alpha", "level", "support", "calibration_devices", "calibration_rows", "query"})
    alpha = exact(payload["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    level = identifier(payload["level"])
    support = {point(*row) for row in rows(payload["support"], MAX_ROWS, 2, minimum=1)}
    if len(support) != len(payload["support"]):
        raise ValueError("duplicate support point")
    device_ids = {identifier(d) for d in rows(payload["calibration_devices"], MAX_ROWS)}
    if len(device_ids) != len(payload["calibration_devices"]):
        raise ValueError("duplicate calibration device")
    if len(device_ids) * len(support) > MAX_ROWS:
        raise ValueError("calibration roster grid exceeds row budget")
    query = payload["query"]
    fields(query, {"device", "level", "predictions"})
    query_device = identifier(query["device"])
    if query_device in device_ids:
        raise ValueError("query device overlaps calibration roster")
    query_level = identifier(query["level"])
    predictions = {}
    for branch, voltage, value in rows(query["predictions"], MAX_ROWS, 3):
        key = point(branch, voltage)
        if key not in support or key in predictions:
            raise ValueError("unexpected or duplicate query point")
        predictions[key] = maybe_exact(value)

    seen = set()
    by_device = {device: {} for device in device_ids}
    level_rows = 0
    for raw_id, raw_level, branch, voltage, residual in rows(payload["calibration_rows"], MAX_ROWS, 5):
        device, row_level = identifier(raw_id), identifier(raw_level)
        key = point(branch, voltage)
        residual = maybe_exact(residual)
        row_key = device, row_level, key
        if device not in device_ids:
            raise ValueError("calibration row has nonroster device")
        if row_key in seen:
            raise ValueError("duplicate calibration device-level point")
        seen.add(row_key)
        if row_level != level:
            continue
        if key not in support:
            raise ValueError("unexpected calibration point at target level")
        level_rows += 1
        if residual is not None:
            by_device[device][key] = residual

    n = len(device_ids)
    quantile = (n + 1) * (1 - alpha)
    rank = -(-quantile.numerator // quantile.denominator)
    missing_devices = sorted(device for device in by_device if len(by_device[device]) != len(support))
    missing_query = [key for key in sorted(support) if predictions.get(key) is None]
    normalized_support = [[branch, str(voltage)] for branch, voltage in sorted(support)]
    plan = {"alpha": str(alpha), "level": level, "support": normalized_support,
            "calibration_devices": sorted(device_ids)}
    plan_digest = sha256(json.dumps(plan, separators=(",", ":"), sort_keys=True).encode("ascii")).hexdigest()
    reasons = []
    if query_level != level:
        reasons.append("QUERY_LEVEL_MISMATCH")
    if not level_rows:
        reasons.append("CALIBRATION_LEVEL_ABSENT")
    if missing_devices:
        reasons.append("INCOMPLETE_CALIBRATION_SUPPORT")
    if missing_query:
        reasons.append("INCOMPLETE_QUERY_SUPPORT")
    if rank > n:
        reasons.append("NO_FINITE_RADIUS_AT_ALPHA")

    radius, intervals, lower_coverage = None, None, None
    if not reasons:
        scores = sorted(max(abs(value) for value in residuals.values()) for residuals in by_device.values())
        q = scores[rank - 1]
        radius = str(q)
        lower_coverage = str(Fraction(rank, n + 1))
        intervals = []
        for branch, voltage in sorted(support):
            predicted = predictions[branch, voltage]
            intervals.append([branch, str(voltage), str(_enforce_budget(predicted - q)),
                              str(_enforce_budget(predicted + q))])
    return {
        "status": "HOLD" if reasons else "PASS",
        "reason_codes": reasons,
        "scope": SCOPE,
        "model_independence_and_device_exchangeability_verified": False,
        "plan_sha256": plan_digest,
        "alpha": str(alpha),
        "level": level,
        "query_device": query_device,
        "required_point_count": len(support),
        "calibration_device_count": n,
        "complete_calibration_device_count": n - len(missing_devices),
        "incomplete_calibration_devices": missing_devices,
        "incomplete_query_points": [[branch, str(voltage)] for branch, voltage in missing_query],
        "rank": rank,
        "rank_coverage_lower_bound_under_assumptions": lower_coverage,
        "radius_a": radius,
        "intervals_a": intervals,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("curve band JSON must be nonempty and bounded")
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
        result = evaluate(payload)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
