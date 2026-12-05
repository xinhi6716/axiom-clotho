#!/usr/bin/env python3
"""Audit how repeated holdout appearances reweight paired absolute losses.

Inputs are pinned, same-layout descriptive receipts. A cell is (fold, owner,
anchor). The same physical owner retains its ID across folds. These aggregations
do not create independent samples, establish lineage, or quantify significance.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, token
    from .predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number
else:
    from audit_benchmark_input_parity import IDENT, token
    from predict_curve_from_saved_ridge import exact, fields, items, pinned, query_number


KEY = ("fold", "owner", "anchor")
VALUES = ("actual", "a", "b")
MAX_CELLS = 20_000


def mean(values):
    total = Fraction(0)
    for value in values:
        total = exact(total + value)
    return exact(total / len(values))


def audit(plan, receipt):
    fields(plan, {"layout", "cells"})
    fields(receipt, {"layout", "cells"})
    layout = token(plan["layout"], IDENT)
    if layout != token(receipt["layout"], IDENT):
        raise ValueError("comparison requires the same pinned layout")

    lock, seen = set(), {}
    for row in items(plan["cells"], 1, MAX_CELLS):
        fields(row, set(KEY))
        cell = tuple(token(row[k], IDENT) for k in KEY)
        if cell in lock:
            raise ValueError("duplicate planned fold-owner-anchor")
        lock.add(cell)
    for row in items(receipt["cells"], 0, MAX_CELLS):
        fields(row, set(KEY + VALUES))
        cell = tuple(token(row[k], IDENT) for k in KEY)
        if cell in seen:
            raise ValueError("duplicate reported fold-owner-anchor")
        seen[cell] = tuple(None if row[k] is None else query_number(row[k]) for k in VALUES)

    missing, extra = sorted(lock - seen.keys()), sorted(seen.keys() - lock)
    unavailable = sorted(k for k in lock & seen.keys() if None in seen[k])
    counts = defaultdict(int)
    for fold, owner, _ in sorted(lock):
        counts[(fold, owner)] += 1
    planned = sorted(counts)
    result = {
        "scope": "DESCRIPTIVE_PAIRED_LOSS_WEIGHTING_NOT_INDEPENDENCE_OR_INFERENCE",
        "layout": layout, "planned_anchors": len(lock),
        "planned_occurrences": len(planned),
        "planned_owners": len({owner for _, owner in planned}),
        "missing": missing, "unexpected": extra, "unavailable": unavailable,
    }
    if missing or extra or unavailable:
        return {**result, "status": "HOLD_ROSTER_NOT_COMPLETE", "summaries": None}

    by_occ = defaultdict(list)
    rows = []
    for (fold, owner, anchor) in sorted(lock):
        y, a, b = seen[(fold, owner, anchor)]
        loss = exact(abs(a - y) - abs(b - y))
        by_occ[(fold, owner)].append(loss)
        rows.append(loss)
    by_owner = defaultdict(list)
    occ = []
    occurrences = []
    for (fold, owner), values in sorted(by_occ.items()):
        value = mean(values)
        by_owner[owner].append(value)
        occ.append(value)
        occurrences.append({"fold": fold, "owner": owner, "anchors": len(values), "delta": str(value)})
    owner_delta = [mean(values) for values in by_owner.values()]
    margins = {"equal_physical_owner": mean(owner_delta),
               "equal_fold_owner_occurrence": mean(occ),
               "equal_anchor_row": mean(rows)}

    def sign(x):
        return "A_LOWER" if x < 0 else "B_LOWER" if x > 0 else "TIE"

    signs = {label: sign(value) for label, value in margins.items()}

    def reversed_between(left, right):
        a, b = signs[left], signs[right]
        return a != b and "TIE" not in (a, b)
    return {**result, "status": "COMPLETE",
            "summaries": {label: str(value) for label, value in margins.items()},
            "directions": signs,
            "strict_reversal": {
                "through_repeat_frequency": reversed_between("equal_physical_owner", "equal_fold_owner_occurrence"),
                "through_anchor_count": reversed_between("equal_fold_owner_occurrence", "equal_anchor_row"),
            },
            "occurrences": occurrences,
            "owners": [{"owner": name, "occurrences": len(values), "delta": str(mean(values))}
                       for name, values in sorted(by_owner.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = parser.parse_args()
    try:
        r = audit(pinned(a.plan, a.expected_plan_sha256),
                  pinned(a.receipt, a.expected_receipt_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"repeated split weighting audit unavailable: {exc}\n")
    print(json.dumps(r, sort_keys=True))
    return int(r["status"] != "COMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())
