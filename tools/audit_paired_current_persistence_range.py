#!/usr/bin/env python3
"""Partition a pinned persistence-duration band on paired recorded waveforms.

The first connected strict absolute-current exceedance with span >= duration
changes only after an episode span. Test the whole band, not a selected grid.
No analog bounds, clock alignment, causal or metrological certainty is implied.
"""
import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
    from .audit_paired_current_persistent_onset import _episodes, _minimum
else:
    import audit_paired_current_dwell as dwell
    from audit_paired_current_persistent_onset import _episodes, _minimum

POLICY = "clotho.persistence-range.v1:strict-abs;connected-span>=duration"
MAX_REGIMES = 4096


def _parameters(bounds, threshold):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError("expected two exact duration endpoints in seconds")
    lower, upper = map(_minimum, bounds)
    threshold = dwell.number(threshold)
    if lower > upper or threshold < 0:
        raise ValueError("unordered duration range or negative threshold")
    return lower, upper, threshold


def policy_sha256(duration_range_s, threshold_a):
    lo, hi, threshold = _parameters(duration_range_s, threshold_a)
    return sha256(f"{POLICY}\n{lo}\n{hi}\n{threshold}\n".encode("ascii")).hexdigest()


def _profile(trace, lo, hi, threshold):
    # Only records can be the earliest episode with span >= a required duration.
    maxima, onsets, pending = [], [], False
    for a, b, ia, ib in _episodes(trace, lo, hi, threshold):
        if a == lo and ia:
            return [], [], "LEFT_CENSORED_FIRST_EPISODE"
        width = b - a
        dwell.budget(width)
        if not maxima or width > maxima[-1]:
            maxima.append(width)
            onsets.append(a)
        pending = b == hi and ib
    return maxima, onsets, ("RIGHT_CENSORED_PENDING" if pending
                            else "NO_QUALIFYING_EPISODE_IN_WINDOW")


def _at(profile, duration, start):
    maxima, onsets, tail = profile
    i = bisect_left(maxima, duration)
    if i == len(maxima):
        return {"status": tail, "onset_s": None}
    onset = onsets[i]
    return {"status": "START_BOUNDARY" if onset == start else "INTERIOR_ONSET",
            "onset_s": str(onset)}


def audit(receipt, *, expected_policy_sha256):
    if not isinstance(receipt, dict) or receipt.keys() != {"paired_receipt", "duration_range_s"}:
        raise ValueError("expected paired_receipt and duration_range_s")
    paired = receipt["paired_receipt"]
    if not isinstance(paired, dict) or "threshold_a" not in paired:
        raise ValueError("expected paired current receipt with exact threshold_a")
    band = receipt["duration_range_s"]
    low, high, threshold = _parameters(band, paired["threshold_a"])
    pin = policy_sha256(band, paired["threshold_a"])
    if not isinstance(expected_policy_sha256, str) or pin != expected_policy_sha256:
        raise ValueError("duration and threshold policy differs from external pin")
    coverage = dwell.audit(paired)
    out = {"scope": "PAIRED_RECORDED_ONSET_OVER_PERSISTENCE_POLICY_BAND",
           "policy_sha256": pin, "pin_scope": "DURATION_BAND_AND_THRESHOLD_NOT_PAIRED_DATA",
           "duration_range_s": [str(low), str(high)], "threshold_a": str(threshold),
           "window_s": coverage["window_s"], "common_admitted_s": coverage["common_admitted_s"],
           "complete_window": coverage["complete_window"], "analysis": None}
    if not out["complete_window"]:
        return out
    lo, hi = map(dwell.number, paired["window_s"])
    profiles = [_profile(dwell.arm(paired[key]), lo, hi, threshold) for key in ("arm_a", "arm_b")]
    edges = sorted({high} | {x for p, _, _ in profiles for x in p if low <= x < high})
    if len(edges) > MAX_REGIMES:
        raise ValueError("too many exact persistence regimes")
    rows, delays, orders = [], [], set()
    left = low
    for no, end in enumerate(edges):
        # Every regime includes its right endpoint. A critical span qualifies
        # at equality, so evaluating the right endpoint represents its cell.
        a, b = (_at(profile, end, lo) for profile in profiles)
        delta = order = None
        if a["status"] == b["status"] == "INTERIOR_ONSET":
            diff = Fraction(b["onset_s"]) - Fraction(a["onset_s"])
            dwell.budget(diff)
            delta = str(diff)
            order = "A_FIRST" if diff > 0 else "B_FIRST" if diff < 0 else "TIED"
            delays.append(diff)
            orders.add(order)
        rows.append({"lower_s": str(left), "upper_s": str(end),
                     "lower_included": no == 0, "upper_included": True,
                     "arm_a": a, "arm_b": b, "b_minus_a_onset_s": delta,
                     "interior_onset_order": order})
        left = end
    all_interior = len(delays) == len(rows)
    out["analysis"] = {"regimes": rows, "every_duration_has_two_interior_onsets": all_interior,
                       "observed_orders": sorted(orders),
                       "robust_order_over_entire_band":
                           next(iter(orders)) if all_interior and len(orders) == 1 else None,
                       "interior_only_delay_bounds_s":
                           [str(min(delays)), str(max(delays))] if delays else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES + 1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=dwell.unique_fields),
                       expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError, RecursionError) as exc:
        print(f"paired persistence range unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(not result["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
