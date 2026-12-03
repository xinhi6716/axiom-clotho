#!/usr/bin/env python3
"""Find longest connected strict current-threshold disagreement (JSON stdin).

Disagreement means exactly one recorded linear interpolant has |I| above
the declared threshold. Endpoints are tested as points, not inferred from
neighboring durations. An excluded singleton separates two episodes; an
included singleton with no neighboring disagreement is a zero-length episode.
The prior paired dwell gate verifies declared clock and original gap coverage,
not analog current, physical safety, or independently aligned clocks.
"""
from fractions import Fraction
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
else:
    import audit_paired_current_dwell as dwell


def atoms(a, b, threshold, left, right):
    zero, one = Fraction(0), Fraction(1)
    cuts = {zero, one}
    slopes = a[1] - a[0], b[1] - b[0]
    for start, slope in zip((a[0], b[0]), slopes):
        if slope:
            for target in (-threshold, threshold):
                root = (target - start) / slope
                if zero < root < one:
                    cuts.add(root)

    def differs(u):
        return (abs(a[0] + slopes[0] * u) > threshold) != (
            abs(b[0] + slopes[1] * u) > threshold)

    width = right - left
    positions = sorted(cuts)
    for k, u in enumerate(positions):
        t = left + width * u
        dwell.budget(t)
        if differs(u):
            yield t, t, True, True
        if k + 1 < len(positions):
            v = positions[k + 1]
            end = left + width * v
            dwell.budget(end)
            if differs((u + v) / 2):
                yield t, end, False, False


def audit(receipt):
    coverage = dwell.audit(receipt)
    result = {
        "scope": "PAIRED_RECORDED_CURRENT_INTERPOLANT_EPISODES_NOT_ANALOG_BOUND",
        "window_s": coverage["window_s"],
        "threshold_a": coverage["threshold_a"],
        "arm_a_coverage_s": coverage["arm_a_coverage_s"],
        "arm_b_coverage_s": coverage["arm_b_coverage_s"],
        "common_admitted_s": coverage["common_admitted_s"],
        "complete_window": coverage["complete_window"],
        "complete_window_episodes": None,
    }
    if not result["complete_window"]:
        return result
    a, b = (dwell.arm(receipt[key]) for key in ("arm_a", "arm_b"))
    lo, hi = map(dwell.number, receipt["window_s"])
    threshold = dwell.number(receipt["threshold_a"])
    knots = sorted({lo, hi} | {t for t in a[0]+b[0] if lo < t < hi})
    count = 0
    accumulated = Fraction(0)
    longest = None

    def finish(ep):
        nonlocal count, accumulated, longest
        width = ep[1] - ep[0]
        count += 1
        accumulated += width
        dwell.budget(accumulated)
        # Traversal is chronological: first at a tied duration is earliest.
        if longest is None or width > longest[1] - longest[0]:
            longest = ep

    current = None
    for left, right in zip(knots, knots[1:]):
        _, av = dwell.span(a, left, right)
        _, bv = dwell.span(b, left, right)
        for p, q, inc_p, inc_q in atoms(av, bv, threshold, left, right):
            if current is None:
                current = (p, q, inc_p, inc_q)
                continue
            x, y, inc_x, inc_y = current
            if p == y and (inc_p or inc_y):
                # At adjacent recorded knots the included point may occur twice.
                current = (x, q, inc_x or (p == x and inc_p), inc_q)
            else:
                finish(current)
                current = (p, q, inc_p, inc_q)
    if current is not None:
        finish(current)
    if accumulated != Fraction(coverage["complete_window_dwell"]["disagreement_s"]):
        raise ValueError("episode durations do not reconcile with paired dwell")
    witness = None
    if longest is not None:
        x, y, inc_x, inc_y = longest
        witness = {"start_s": str(x), "end_s": str(y),
                   "start_included": inc_x, "end_included": inc_y}
    result["complete_window_episodes"] = {
        "episode_count": count,
        "cumulative_disagreement_s": str(accumulated),
        "longest_disagreement_s": str(longest[1] - longest[0] if longest else 0),
        "earliest_longest_episode": witness,
    }
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES + 1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=dwell.unique_fields))
    except (ValueError, RecursionError) as exc:
        print(f"paired current disagreement episodes unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(not result["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
