#!/usr/bin/env python3
"""Compare a single proposed read by its exact coarsened forecast separation.

Bin j is first switch by horizons[j] but after the preceding horizon; the
last bin is later than the final horizon, not necessarily never. A scheduled
read at boundary j reports which side of bin j the first switch occurred
on. Identical, persistent and non-disturbing read semantics are assumed,
not established. We compare two frozen complete PMFs, not outcomes or power.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import budget as arithmetic_budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget as arithmetic_budget, number, unique_fields

MAX_BYTES = 1_000_000
MAX_HORIZONS = 128
LABEL = re.compile(r"[A-Za-z0-9_.:-]{1,60}\Z")


def _pmf(values, count):
    if type(values) is not list or len(values) != count:
        raise ValueError("each PMF must cover all event bins and the beyond-final bin")
    p = tuple(map(number, values))
    if min(p) < 0 or sum(p) != 1:
        raise ValueError("each PMF must be nonnegative and sum exactly to one")
    return p


def _projection(p, q, boundaries):
    left = 0
    classes = []
    tv = Fraction()
    for right in (*boundaries, len(p)-1):
        a, b = sum(p[left:right+1]), sum(q[left:right+1])
        tv += abs(a-b)/2
        arithmetic_budget(a, b, tv)
        classes.append({"first_index": left, "last_index": right,
                        "mass_a": str(a), "mass_b": str(b)})
        left = right+1
    return tv, classes


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    seal = sha256(raw).hexdigest()
    if seal != expected_sha256:
        raise ValueError("receipt SHA-256 differs from the external pin")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    fields = {"horizons", "pmf_a", "pmf_b", "existing_boundaries", "candidates", "budget"}
    if type(doc) is not dict or doc.keys() != fields:
        raise ValueError("unexpected receipt fields")
    values = doc["horizons"]
    if type(values) is not list or not 1 <= len(values) <= MAX_HORIZONS:
        raise ValueError("expected a nonempty bounded horizon grid")
    h = tuple(map(number, values))
    if h[0] <= 0 or any(b <= a for a,b in zip(h,h[1:])):
        raise ValueError("horizons must be positive and strictly increasing")
    p, q = (_pmf(doc[k], len(h)+1) for k in ("pmf_a", "pmf_b"))
    selected = doc["existing_boundaries"]
    if (type(selected) is not list or len(selected) > len(h)
            or any(type(j) is not int or not 0 <= j < len(h) for j in selected)
            or any(b <= a for a,b in zip(selected,selected[1:]))):
        raise ValueError("existing boundaries must be increasing horizon indices")
    cap = number(doc["budget"])
    if cap < 0:
        raise ValueError("budget cannot be negative")
    candidates = doc["candidates"]
    if type(candidates) is not dict or len(candidates) > len(h)-len(selected):
        raise ValueError("candidates exceed the remaining new boundaries")
    baseline, original = _projection(p,q,selected)
    seen = set(selected)
    best = None
    optimizers = []
    cases = {}
    for label,row in sorted(candidates.items()):
        if not LABEL.fullmatch(label) or type(row) is not dict or row.keys() != {"boundary","cost"}:
            raise ValueError("expected candidate ID, boundary and cost")
        j = row["boundary"]
        if type(j) is not int or not 0 <= j < len(h) or j in seen:
            raise ValueError("candidate boundary must split a class and may appear only once")
        seen.add(j)
        cost = number(row["cost"])
        if cost < 0:
            raise ValueError("candidate cost cannot be negative")
        tv, projection = _projection(p,q,sorted([*selected,j]))
        fits = cost <= cap
        if fits and (best is None or tv > best):
            best, optimizers = tv, [label]
        elif fits and tv == best:
            optimizers.append(label)
        cases[label] = {"boundary": j, "horizon": str(h[j]), "cost": str(cost),
                        "within_budget": fits, "total_variation": str(tv),
                        "incremental_total_variation": str(tv-baseline),
                        "breaks_baseline_indistinguishability": baseline == 0 < tv,
                        "classes": projection}
    return {"scope": "DESIGN_ONLY_EXACT_FORECAST_SEPARATION_SINGLE_READ_NOT_POWER",
            "receipt_sha256": seal, "budget": str(cap), "baseline_total_variation": str(baseline),
            "baseline_classes": original, "candidates": cases,
            "affordable_maximizers": optimizers,
            "best_affordable_total_variation": None if best is None else str(best),
            "any_affordable_breaks_indistinguishability": baseline == 0 and best is not None and best > 0}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--expected-sha256", required=True)
    a = cli.parse_args(argv)
    try:
        with a.receipt.open("rb") as f:
            r = audit(f.read(MAX_BYTES+1),a.expected_sha256)
    except (OSError,ValueError,RecursionError) as exc:
        cli.exit(2,f"switch probe-grid information unavailable: {exc}\n")
    print(json.dumps(r,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
