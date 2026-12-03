#!/usr/bin/env python3
"""Sharp signed threshold dwell under externally pinned current slew caps.

For each arm I is a real-valued Lipschitz function, exact at timestamps.
A lower and an upper feasible envelope attain minimum and maximum strict
I > threshold dwell. Arms share the declared time coordinate, not uncertainty
parameters. This conditional result is not instrument or safety validation.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
else:
    import audit_paired_current_dwell as dwell


def _policy(threshold, caps):
    if not isinstance(caps, list) or len(caps) != 2:
        raise ValueError("need two exact nonnegative slew caps")
    a, b = map(dwell.number, caps)
    if min(a, b) < 0:
        raise ValueError("slew caps must be nonnegative")
    return dwell.number(threshold), a, b


def policy_sha256(threshold_a, slope_caps_a_per_s):
    values = _policy(threshold_a, slope_caps_a_per_s)
    return sha256("\n".join(map(str, ("clotho.signed-slew-dwell.v1", *values, "")))
                  .encode("ascii")).hexdigest()


def _arm(item, left, right, threshold, cap):
    t, i, gap = dwell.arm(item)
    if left not in t or right not in t:
        return {"status": "HOLD_MISSING_EXACT_WINDOW_ANCHOR"}
    start, stop = t.index(left), t.index(right)
    low = high = Fraction()
    for j in range(start, stop):
        a, b = i[j:j+2]
        width = t[j+1]-t[j]
        def hold(reason):
            return {"status": reason, "first_interval_s": list(map(str, t[j:j+2]))}
        if width > gap:
            return hold("HOLD_ORIGINAL_ADJACENCY_GAP")
        if abs(b-a) > cap*width:
            return hold("HOLD_ANCHORS_CONTRADICT_SLEW_CAP")
        if cap == 0:
            if a > threshold:
                low += width
                high += width
        else:
            # Lower envelope is max of two descending endpoint cones:
            # union of (0,(a-h)/cap) and (width-(b-h)/cap,width).
            left_len = max(0, min(width, (a-threshold)/cap))
            right_len = max(0, min(width, (b-threshold)/cap))
            low += min(width, left_len + right_len)
            # Upper envelope is min of two ascending endpoint cones:
            # intersection of ((h-a)/cap,width-(h-b)/cap) with the window.
            first = max(0, (threshold-a)/cap)
            last = min(width, width-(threshold-b)/cap)
            high += max(0, last-first)
        dwell.budget(low, high)
    return {"status": "BOUNDED", "interval_count": stop-start,
            "strict_above_duration_bounds_s": list(map(str, (low, high)))}


def audit(receipt, *, expected_policy_sha256):
    fields = {"time_basis", "window_s", "arm_a", "arm_b", "threshold_a", "slope_caps_a_per_s"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid signed slew-dwell receipt fields")
    threshold, cap_a, cap_b = _policy(receipt["threshold_a"], receipt["slope_caps_a_per_s"])
    policy = policy_sha256(receipt["threshold_a"], receipt["slope_caps_a_per_s"])
    if policy != expected_policy_sha256:
        raise ValueError("threshold or slew caps differ from external SHA-256 policy")
    if receipt["time_basis"] != dwell.BASIS:
        raise ValueError("shared time coordinate must be established externally")
    window = receipt["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected [start_s, end_s] window")
    left, right = map(dwell.number, window)
    if left >= right:
        raise ValueError("require strictly positive window")
    arms = {key: _arm(receipt[key], left, right, threshold, cap)
            for key, cap in zip(("arm_a", "arm_b"), (cap_a, cap_b))}
    result = {"scope": "SIGNED_SLEW_DWELL_CONDITIONAL_NOT_ANALOG_VERIFICATION",
              "threshold_a": str(threshold), "policy_sha256": policy,
              "window_s": list(map(str, (left, right))), "arms": arms,
              "b_minus_a_strict_above_bounds_s": None, "status": "HOLD"}
    a, b = arms["arm_a"], arms["arm_b"]
    if a["status"] == b["status"] == "BOUNDED":
        al, ah = map(Fraction, a["strict_above_duration_bounds_s"])
        bl, bh = map(Fraction, b["strict_above_duration_bounds_s"])
        low, high = bl-ah, bh-al
        dwell.budget(low, high)
        result.update(status="BOUNDED", b_minus_a_strict_above_bounds_s=list(map(str, (low, high))))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES+1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte cap")
        receipt = json.loads(raw, object_pairs_hook=dwell.unique_fields)
        result = audit(receipt, expected_policy_sha256=args.expected_policy_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"paired signed slew dwell unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
