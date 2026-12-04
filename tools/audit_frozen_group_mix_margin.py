#!/usr/bin/env python3
"""Bound a fixed paired benchmark over a declared deployment group mix.

The case-level loss envelopes are independently variable inside the supplied
sets. Each group averages all its frozen cases; accepted cases cannot silently
replace the roster. Group mixture weights sum to one within declared bounds.
This is deterministic identification over a declared set, not a population CI.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number


def index(rows, key, keys):
    out = {}
    for row in rows:
        fields(row, keys)
        ident = row[key]
        if not match(ident, IDENT) or ident in out:
            raise ValueError(f"invalid or repeated {key}")
        out[ident] = row
    return out


def add_all(values):
    total = Fraction(0)
    for v in values:
        total = exact(total + v)
    return total


def loss_box(value, largest):
    if value is None:
        return Fraction(0), largest
    lo, hi = map(query_number, items(value, 2, 2))
    if not 0 <= lo <= hi <= largest:
        raise ValueError("loss interval lies outside the declared loss bound")
    return lo, hi


def optimize(coeff, bounds, *, maximize):
    weights = {k: lo for k, (lo, _) in bounds.items()}
    free = exact(1 - add_all(weights.values()))
    # Send each free unit to the cheapest or most expensive remaining group.
    ordered = sorted(coeff, key=lambda k: (-coeff[k] if maximize else coeff[k], k))
    for k in ordered:
        change = min(free, exact(bounds[k][1] - weights[k]))
        weights[k] = exact(weights[k] + change)
        free = exact(free - change)
        if free == 0:
            break
    if free != 0:
        raise ArithmeticError("unallocated weight on a feasible mix")
    extreme = add_all(exact(weights[k] * coeff[k]) for k in sorted(weights))
    return extreme, {k: str(weights[k]) for k in sorted(weights)}


def audit(plan, evidence):
    fields(plan, {"max_loss", "groups", "cases"})
    fields(evidence, {"rows"})
    largest = query_number(plan["max_loss"])
    if largest <= 0:
        raise ValueError("max_loss must be positive")
    groups = index(items(plan["groups"], 1, 128), "group_id",
                   {"group_id", "weight_lo", "weight_hi"})
    cases = index(items(plan["cases"], 1, 2048), "case_id", {"case_id", "group_id"})
    outcomes = index(items(evidence["rows"], 0, len(cases)), "case_id",
                     {"case_id", "candidate_loss", "baseline_loss"})
    if outcomes.keys() - cases.keys():
        raise ValueError("evidence contains a case outside the frozen roster")
    bounds, joined = {}, {k: [] for k in sorted(groups)}
    for k in sorted(groups):
        g = groups[k]
        lo, hi = query_number(g["weight_lo"]), query_number(g["weight_hi"])
        if not 0 <= lo <= hi <= 1:
            raise ValueError("invalid deployment weight box")
        bounds[k] = lo, hi
    if not add_all(lo for lo, hi in bounds.values()) <= 1 <= add_all(hi for lo, hi in bounds.values()):
        raise ValueError("declared mixture bounds cannot sum to one")
    for k in sorted(cases):
        g = cases[k]["group_id"]
        if not match(g, IDENT) or g not in joined:
            raise ValueError("case group not in frozen mixture")
        r = outcomes.get(k)
        ca, ba = (r["candidate_loss"], r["baseline_loss"]) if r else (None, None)
        alo, ahi = loss_box(ca, largest)
        blo, bhi = loss_box(ba, largest)
        joined[g].append((exact(alo - bhi), exact(ahi - blo), ca is None or ba is None))
    report, low_coeff, high_coeff = [], {}, {}
    for g, rows in joined.items():
        n = len(rows)
        if not n:
            raise ValueError("every declared mixture group needs a frozen case")
        low = low_coeff[g] = exact(add_all(a for a, _, _ in rows) / n)
        high = high_coeff[g] = exact(add_all(b for _, b, _ in rows) / n)
        report.append({"group_id": g, "planned": n, "has_unobserved_loss": sum(c for _, _, c in rows),
                       "difference_lower": str(low), "difference_upper": str(high)})
    lower, min_weights = optimize(low_coeff, bounds, maximize=False)
    upper, max_weights = optimize(high_coeff, bounds, maximize=True)
    return {"scope": "FROZEN_GROUP_MIX_PAIRED_LOSS_ENVELOPE_NOT_POPULATION",
            "contrast": "CANDIDATE_MINUS_BASELINE", "lower": str(lower), "upper": str(upper),
            "status": ("CANDIDATE_LOWER_FOR_ALL" if upper < 0 else
                       "BASELINE_LOWER_FOR_ALL" if lower > 0 else
                       "TIED_FOR_ALL" if lower == upper == 0 else "UNRESOLVED"),
            "groups": report, "min_weights": min_weights, "max_weights": max_weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "evidence"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = parser.parse_args()
    try:
        value = audit(pinned(a.plan, a.expected_plan_sha256),
                      pinned(a.evidence, a.expected_evidence_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"group-mix audit unavailable: {exc}\n")
    print(json.dumps({**value, "plan_sha256": a.expected_plan_sha256,
                      "evidence_sha256": a.expected_evidence_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
