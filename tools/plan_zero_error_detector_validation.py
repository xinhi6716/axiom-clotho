#!/usr/bin/env python3
"""Plan a simultaneous one-sided zero-error detector validation.

Under IID Bernoulli trials within a cell, n observed trials and no errors give
a one-sided exact upper bound at most u if (1-u)**n <= delta. Bonferroni
combines preallocated cell failure probabilities without assuming independence
between cells. This tool checks declarations and counts, not IID, reference
validity, or transport. The zero-error rule is not an analysis of nonzero errors.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

MAX_N = 4096
MAX_CELLS = 32


def probability(x):
    p = _num(x)
    if not 0 < p < 1 or max(p.numerator.bit_length(), p.denominator.bit_length()) > 64:
        raise ValueError("expected an exact probability in (0,1) within 64-bit bounds")
    return p


def threshold(delta, target):
    """Return the exact minimum n within the supported roster, or None."""
    a, b = target.denominator - target.numerator, target.denominator
    def sufficient(n):
        return pow(a, n) * delta.denominator <= pow(b, n) * delta.numerator

    lo, hi = 0, 1
    while not sufficient(hi):
        if hi == MAX_N:
            return None
        lo, hi = hi, min(MAX_N, 2 * hi)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if sufficient(mid):
            hi = mid
        else:
            lo = mid
    return hi


def count(x, limit):
    if type(x) is not int or not 0 <= x <= limit:
        raise ValueError("expected a count within its declared roster")
    return x


def evaluate(plan):
    _keys(plan, ("family_delta", "cells"))
    family_delta = probability(plan["family_delta"])
    cells = plan["cells"]
    if type(cells) is not dict or not 1 <= len(cells) <= MAX_CELLS:
        raise ValueError("expected a bounded nonempty cell roster")
    total_delta = Fraction()
    out = {}
    for cell, c in sorted(cells.items()):
        _id(cell)
        _keys(c, ("delta", "target_upper", "planned_n", "qualified_n", "errors", "independent"))
        delta, target = probability(c["delta"]), probability(c["target_upper"])
        total_delta += delta
        planned = count(c["planned_n"], MAX_N)
        observed, errors, independent = c["qualified_n"], c["errors"], c["independent"]
        if not planned:
            raise ValueError("planned_n must be positive")
        if independent is not None and type(independent) is not bool:
            raise ValueError("independent must be boolean or null")
        if observed is not None:
            count(observed, planned)
        if errors is not None:
            if observed is None:
                raise ValueError("errors require a qualified count")
            count(errors, observed)
        minimum = threshold(delta, target)
        if minimum is None:
            reason = "MINIMUM_EXCEEDS_SUPPORTED_ROSTER"
        elif planned < minimum:
            reason = "PLAN_BELOW_MINIMUM"
        elif independent is not True:
            reason = "INDEPENDENCE_NOT_DECLARED"
        elif errors is not None and errors > 0:
            reason = "NONZERO_ERRORS"
        elif observed != planned or errors is None:
            reason = "ROSTER_INCOMPLETE"
        else:
            reason = None
        out[cell] = {
            "minimum_n": minimum, "planned_n": planned, "qualified_n": observed,
            "errors": errors, "independent": independent,
            "delta": str(delta), "target_upper": str(target),
            "status": "PASS" if reason is None else "HOLD", "reason": reason,
        }
    allocation_ok = total_delta <= family_delta
    return {
        "scope": "ZERO_ERROR_IID_DECLARATION_BONFERRONI_NOT_TRANSPORT_PROOF",
        "status": "PASS" if allocation_ok and all(c["status"] == "PASS" for c in out.values()) else "HOLD",
        "family_delta": str(family_delta), "allocated_delta": str(total_delta),
        "allocation_ok": allocation_ok, "cells": out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--expected-plan-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        out = evaluate(_pinned(args.plan, args.expected_plan_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    print(json.dumps(dict(out, plan_sha256=args.expected_plan_sha256), sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
