#!/usr/bin/env python3
"""Evaluate paired MAE on each complete, actual common inference layout.

Freeze the list of layouts and anchors before scoring. A and B predictions must
be supplied for the same layout and anchor; the tool never mixes rows or arms
across layouts. Bounds describe the tested declared layouts only, not unseen
layouts, statistical uncertainty, or proof that the runtime executed a layout.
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


MAX_LAYOUTS = 64
MAX_ANCHORS = 10_000
MAX_PAIRS = 40_000


def anchor_key(row):
    return token(row["owner"], IDENT), token(row["anchor"], IDENT)


def keyed_rows(rows, values):
    found = {}
    for row in items(rows, 0, MAX_ANCHORS):
        fields(row, {"owner", "anchor", *values})
        key = anchor_key(row)
        if key in found:
            raise ValueError("duplicate anchor in one table")
        found[key] = tuple(None if row[v] is None else query_number(row[v]) for v in values)
    return found


def compare_keys(expected, rows):
    return {"missing": sorted(expected - rows.keys()),
            "unplanned": sorted(rows.keys() - expected),
            "unknown": sorted(k for k in expected & rows.keys() if None in rows[k])}


def audit(plan, receipt):
    fields(plan, {"layouts", "anchors"})
    fields(receipt, {"truth", "layouts"})
    listing = items(plan["layouts"], 1, MAX_LAYOUTS)
    planned = {token(k, IDENT) for k in listing}
    anchors = set()
    for row in items(plan["anchors"], 1, MAX_ANCHORS):
        fields(row, {"owner", "anchor"})
        anchors.add(anchor_key(row))
    if len(planned) != len(listing) or len(anchors) != len(plan["anchors"]):
        raise ValueError("duplicate planned layout or anchor")
    if len(planned) * len(anchors) > MAX_PAIRS:
        raise ValueError("planned layout/anchor product exceeds budget")

    truth = keyed_rows(receipt["truth"], ("actual",))
    truth_issues = compare_keys(anchors, truth)
    observed = {}
    receipt_count = 0
    for row in items(receipt["layouts"], 0, MAX_LAYOUTS):
        fields(row, {"layout_id", "predictions"})
        ident = token(row["layout_id"], IDENT)
        if ident in observed:
            raise ValueError("duplicate actual layout")
        receipt_count += len(items(row["predictions"], 0, MAX_ANCHORS))
        if receipt_count > MAX_PAIRS:
            raise ValueError("observed layout/anchor product exceeds budget")
        observed[ident] = keyed_rows(row["predictions"], ("a", "b"))
    missing = sorted(planned - observed.keys())
    unplanned = sorted(observed.keys() - planned)
    owner_counts = Counter(k[0] for k in anchors)
    weights = {k: Fraction(1, n * len(owner_counts)) for k, n in owner_counts.items()}
    scores, issues = {}, {}
    for ident in sorted(planned & observed.keys()):
        rows = observed[ident]
        problem = compare_keys(anchors, rows)
        if any(problem.values()):
            issues[ident] = problem
            continue
        if any(truth_issues.values()):
            continue
        sa, sb = Fraction(0), Fraction(0)
        for key in sorted(anchors):
            y, = truth[key]
            a, b = rows[key]
            w = weights[key[0]]
            sa = exact(sa + exact(abs(a - y) * w))
            sb = exact(sb + exact(abs(b - y) * w))
        scores[ident] = sa, sb, exact(sa - sb)
    result = {
        "scope": "EQUAL_OWNER_PAIRED_MAE_OVER_DECLARED_COMPLETE_LAYOUTS",
        "owner_count": len(owner_counts), "anchor_count": len(anchors),
        "truth_issues": truth_issues, "missing_layouts": missing,
        "unplanned_layouts": unplanned, "layout_issues": issues,
        "scores": {ident: {"mae_a": str(a), "mae_b": str(b), "a_minus_b": str(d)}
                   for ident, (a, b, d) in scores.items()},
        "mae_a_minus_b": None, "min_layouts": [], "max_layouts": [],
    }
    if missing or unplanned or issues or any(truth_issues.values()):
        return {**result, "status": "HOLD_INCOMPLETE_OR_MISMATCHED_LAYOUTS"}
    lo = min(v[2] for v in scores.values())
    hi = max(v[2] for v in scores.values())
    status = ("A_STRICTLY_BETTER_IN_EVERY_LAYOUT" if hi < 0 else
              "B_STRICTLY_BETTER_IN_EVERY_LAYOUT" if lo > 0 else
              "NO_STRICT_ORDER_ACROSS_LAYOUTS")
    return {**result, "status": status, "mae_a_minus_b": [str(lo), str(hi)],
            "min_layouts": [k for k, v in scores.items() if v[2] == lo],
            "max_layouts": [k for k, v in scores.items() if v[2] == hi]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256),
                       pinned(a.receipt, a.expected_receipt_sha256))
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"layout comparison unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["mae_a_minus_b"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
