#!/usr/bin/env python3
"""Compare first strict |I| exceedance on paired recorded interpolants.

Use a declared common clock and original adjacency caps. The infimum of an
exceedance interval need not itself pass the strict threshold. Onset before
the window is unknown when the current is already above at the start. An
onset boundary at window start has no interior lead-in. A trace that never
exceeds is right-censored; it is not assigned a zero or a latency at window
end. The signed delay is reported only for two interior onsets. This is not
an analog-response, physical event, or independent clock-alignment claim.

With --audit-prefix, an incomplete window may still identify onset when
each onset precedes that arm's first unsupported segment. Later supported
islands cannot identify first onset after a gap. An incomplete-window
report keeps its HOLD exit status. Uses the paired dwell receipt on stdin.
"""
import argparse
from fractions import Fraction
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
else:
    import audit_paired_current_dwell as dwell


def first_onset(trace, lo, hi, threshold):
    times, _, _ = trace
    cuts = [lo, *(t for t in times if lo < t < hi), hi]
    for left, right in zip(cuts, cuts[1:]):
        kind, values = dwell.span(trace, left, right)
        if kind != "admitted":
            raise ValueError("first onset requires complete original-gap coverage")
        start, end = values
        if abs(start) > threshold:
            if left != lo:
                raise ValueError("interior prevalence contradicts continuity")
            return {"status": "ALREADY_ABOVE_AT_START", "boundary_s": None,
                    "boundary_is_exceedance": None}
        # |linear| is convex on each segment. If neither endpoint exceeds,
        # no point inside exceeds. Otherwise the final sign picks the exit
        # from the closed non-exceedance band, even across a sign reversal.
        if abs(end) > threshold:
            target = threshold if end > 0 else -threshold
            root = left + (right - left) * (target - start) / (end - start)
            dwell.budget(root)
            return {
                "status": "START_BOUNDARY" if root == lo else "INTERIOR_ONSET",
                "boundary_s": str(root),
                "boundary_is_exceedance": False,
            }
    return {"status": "RIGHT_CENSORED", "boundary_s": None,
            "boundary_is_exceedance": None}


def supported_prefix(trace, lo, hi, threshold):
    times, _, _ = trace
    cuts = [lo, *(t for t in times if lo < t < hi), hi]
    end, stop = hi, None
    for left, right in zip(cuts, cuts[1:]):
        kind, _ = dwell.span(trace, left, right)
        if kind != "admitted":
            end, stop = left, kind
            break
    if end == lo:
        result = {"status": "HOLD_NO_SUPPORTED_PREFIX", "boundary_s": None,
                  "boundary_is_exceedance": None}
    else:
        result = first_onset(trace, lo, end, threshold)
        if stop is not None and result["status"] == "RIGHT_CENSORED":
            result["status"] = "HOLD_FIRST_GAP_BEFORE_ONSET"
    return {**result, "prefix_end_s": str(end), "stop_reason": stop}


def compare_interior(a, b):
    if a["status"] != "INTERIOR_ONSET" or b["status"] != "INTERIOR_ONSET":
        return None, None
    # Derived fractions may exceed the input string length guard.
    delta = Fraction(b["boundary_s"]) - Fraction(a["boundary_s"])
    dwell.budget(delta)
    return str(delta), "A_FIRST" if delta > 0 else "B_FIRST" if delta < 0 else "TIED"


def audit(receipt, *, audit_prefix=False):
    coverage = dwell.audit(receipt)
    out = {
        "scope": "PAIRED_RECORDED_CURRENT_INTERPOLANT_ONSET_NOT_ANALOG_LATENCY",
        "window_s": coverage["window_s"],
        "threshold_a": coverage["threshold_a"],
        "arm_a_coverage_s": coverage["arm_a_coverage_s"],
        "arm_b_coverage_s": coverage["arm_b_coverage_s"],
        "common_admitted_s": coverage["common_admitted_s"],
        "complete_window": coverage["complete_window"],
        "complete_window_onset": None,
    }
    if not out["complete_window"] and not audit_prefix:
        return out
    lo, hi = map(dwell.number, receipt["window_s"])
    threshold = dwell.number(receipt["threshold_a"])
    traces = [dwell.arm(receipt[key]) for key in ("arm_a", "arm_b")]

    def paired(a, b):
        delay, order = compare_interior(a, b)
        return {"arm_a": a, "arm_b": b, "b_minus_a_onset_s": delay,
                "interior_onset_order": order}

    if out["complete_window"]:
        out["complete_window_onset"] = paired(
            *(first_onset(trace, lo, hi, threshold) for trace in traces))
    if audit_prefix:
        out["supported_prefix_onset"] = paired(
            *(supported_prefix(trace, lo, hi, threshold) for trace in traces))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-prefix", action="store_true")
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES + 1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=dwell.unique_fields)
        result = audit(receipt, audit_prefix=args.audit_prefix)
    except (ValueError, RecursionError) as exc:
        print(f"paired current onset unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(not result["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
