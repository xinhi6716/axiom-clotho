#!/usr/bin/env python3
"""Exact synthetic order check for discrete two-state transitions.

Trials start in H. Each occurrence permits one transition at the segment end;
SET probability p applies in H and recovery probability q applies in L.
First-hit is an absorbing bookkeeping flag, not an assertion that the physical
state is absorbing. Durations label boundaries; they do not interpolate a
continuous-time hazard. No measured data or mechanism identification.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
else:
    from audit_benchmark_input_parity import IDENT, token
    from predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number


def prob(x):
    x = query_number(x)
    if not 0 <= x <= 1:
        raise ValueError("transition probability outside [0,1]")
    return x


def audit(plan):
    fields(plan, {"segments", "orders", "tail"})
    segment = {}
    for row in items(plan["segments"], 1, 32):
        fields(row, {"id", "duration", "set", "recover"})
        name = token(row["id"], IDENT)
        duration = query_number(row["duration"])
        if name in segment or duration <= 0:
            raise ValueError("duplicate segment or nonpositive duration")
        segment[name] = (duration, prob(row["set"]), prob(row["recover"]))

    tail = plan["tail"]
    tail_dt, tail_q = Fraction(0), Fraction(0)
    if tail is not None:
        fields(tail, {"duration", "recover"})
        tail_dt, tail_q = query_number(tail["duration"]), prob(tail["recover"])
        if tail_dt <= 0:
            raise ValueError("nonpositive common-tail duration")

    roster, seen, seen_layouts, out = None, set(), set(), {}
    for row in items(plan["orders"], 2, 32):
        fields(row, {"id", "sequence"})
        name = token(row["id"], IDENT)
        seq = tuple(token(x, IDENT) for x in items(row["sequence"], 1, 64))
        counts = Counter(seq)
        if name in seen or seq in seen_layouts:
            raise ValueError("duplicate order ID or identical sequence")
        if set(counts) != set(segment) or (roster is not None and counts != roster):
            raise ValueError("orders must use the same declared segment multiset")
        roster = counts
        seen.add(name)
        seen_layouts.add(seq)
        time, unhit, low = Fraction(0), Fraction(1), Fraction(0)
        hits = []
        for i, s in enumerate(seq, 1):
            dt, p, q = segment[s]
            first = exact(unhit * p)
            unhit = exact(unhit - first)
            low = exact(exact((1 - low) * p) + exact(low * (1 - q)))
            time = exact(time + dt)
            hits.append({"position": i, "segment": s, "end_time": str(time),
                         "first_hit_mass": str(first)})
        out[name] = {"ever_hit": str(1 - unhit), "first_hits": hits,
                     "reversible_before_tail": str(low),
                     "reversible_at_read": str(exact(low * (1 - tail_q))),
                     "read_time": str(exact(time + tail_dt))}

    baseline = {r["ever_hit"] for r in out.values()}
    if len(baseline) != 1:
        raise ArithmeticError("same-multiset first-hit invariant broken")
    ranked = sorted((Fraction(v["reversible_at_read"]), k) for k,v in out.items())
    low, hi = ranked[0], ranked[-1]
    return {"scope": "DISCRETE_SYNTHETIC_TRANSITION_MODEL_NOT_PHYSICAL_ACCEPTANCE",
            "ever_hit_invariant": baseline.pop(), "orders": out,
            "read_order_witness": None if low[0] == hi[0] else
            {"low_order": low[1], "high_order": hi[1], "gap": str(exact(hi[0] - low[0]))}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    args = p.parse_args()
    try:
        result = audit(pinned(args.plan, args.expected_plan_sha256))
    except (ValueError, ArithmeticError, OSError, RecursionError) as e:
        p.exit(2, f"order control unavailable: {e}\n")
    print(json.dumps({**result, "plan_sha256": args.expected_plan_sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
