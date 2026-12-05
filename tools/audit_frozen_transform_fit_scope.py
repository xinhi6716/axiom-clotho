#!/usr/bin/env python3
"""Reconcile transform fit receipts with independently pinned fold contracts.

For data-fitted transforms, max_source_tick is inclusive and refers to the
latest source information consumed to construct the fit row, not the row's
nominal measurement time. Fixed physical references require a matching
reference artifact pin and no fit rows. Receipts alone do not attest execution.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .audit_benchmark_input_parity import HEX, IDENT, entries, fields, pinned, token
    from .audit_feature_availability_at_origin import tick
else:
    from audit_benchmark_input_parity import HEX, IDENT, entries, fields, pinned, token
    from audit_feature_availability_at_origin import tick

TRAIN_FIT = "TRAIN_FIT"
FIXED_PHYSICAL = "FIXED_PHYSICAL"
KEY = {"fold_id", "transform_id"}
SPEC = KEY | {"mode", "reference_sha256"}


def ids(rows, minimum=0):
    seq = [token(x, IDENT) for x in entries(rows, minimum)]
    if len(set(seq)) != len(seq):
        raise ValueError("duplicate row ID")
    return set(seq)


def key(row):
    return token(row["fold_id"], IDENT), token(row["transform_id"], IDENT)


def mode_reference(row):
    mode = row["mode"]
    if mode not in (TRAIN_FIT, FIXED_PHYSICAL):
        raise ValueError("unsupported transform fit mode")
    ref = row["reference_sha256"]
    if mode == FIXED_PHYSICAL:
        token(ref, HEX)
    elif ref is not None:
        raise ValueError("fit mode must not declare a fixed reference")
    return mode, ref


def audit(plan, receipt):
    fields(plan, {"clock", "folds", "transforms"})
    fields(receipt, {"clock", "transforms"})
    clock = token(plan["clock"], IDENT)
    if clock != token(receipt["clock"], IDENT):
        raise ValueError("no common declared timebase")

    folds = {}
    for row in entries(plan["folds"]):
        fields(row, {"fold_id", "train_rows", "held_rows", "origin_tick"})
        f = token(row["fold_id"], IDENT)
        training, held = ids(row["train_rows"], 1), ids(row["held_rows"])
        if f in folds or training & held:
            raise ValueError("duplicate fold or overlapping train and held row IDs")
        folds[f] = training, held, tick(row["origin_tick"])

    expected = {}
    for row in entries(plan["transforms"]):
        fields(row, SPEC | {"fit_rows"})
        k = key(row)
        mode, ref = mode_reference(row)
        required = ids(row["fit_rows"], int(mode == TRAIN_FIT))
        if k in expected or k[0] not in folds:
            raise ValueError("duplicate transform or undeclared fold")
        if not required <= folds[k[0]][0] or (mode == FIXED_PHYSICAL and required):
            raise ValueError("planned fit rows do not match the mode or training fold")
        expected[k] = mode, ref, required

    seen = {}
    for row in entries(receipt["transforms"], 0):
        fields(row, SPEC | {"rows"})
        k = key(row)
        if k in seen:
            raise ValueError("duplicate actual transform receipt")
        mode, ref = mode_reference(row)
        actual = {}
        for r in entries(row["rows"], 0):
            fields(r, {"row_id", "max_source_tick"})
            rid = token(r["row_id"], IDENT)
            if rid in actual:
                raise ValueError("duplicate actual fit row")
            src = r["max_source_tick"]
            actual[rid] = None if src is None else tick(src)
        seen[k] = mode, ref, actual

    witnesses = []
    definite = False
    for k in sorted(expected.keys() | seen.keys()):
        def add(reason, *, contradiction=True, **context):
            nonlocal definite
            definite |= contradiction
            witnesses.append({"fold_id": k[0], "transform_id": k[1], "reason": reason, **context})

        if k not in expected:
            add("UNPLANNED_TRANSFORM")
            continue
        if k not in seen:
            add("MISSING_TRANSFORM", contradiction=False)
            continue
        mode, ref, required = expected[k]
        observed_mode, observed_ref, actual = seen[k]
        if observed_mode != mode:
            add("WRONG_MODE", expected=mode, actual=observed_mode)
        elif ref != observed_ref:
            add("WRONG_REFERENCE", expected=ref, actual=observed_ref)
        _, held, origin = folds[k[0]]
        for rid in sorted(required | actual.keys()):
            if rid not in actual:
                add("MISSING_FIT_ROW", contradiction=False, row_id=rid)
                continue
            if rid not in required:
                reason = ("FIT_ROW_FOR_FIXED_REFERENCE" if mode == FIXED_PHYSICAL else
                          "HELD_FIT_ROW" if rid in held else "UNPLANNED_FIT_ROW")
                add(reason, row_id=rid)
            latest = actual[rid]
            if latest is None:
                add("UNKNOWN_SOURCE_HORIZON", contradiction=False, row_id=rid)
            elif latest > origin:
                add("POST_ORIGIN_SOURCE", row_id=rid, max_source_tick=latest, origin_tick=origin)

    return {"status": "CONTRADICTED" if definite else "HOLD" if witnesses else "PASS",
            "clock": clock, "scope": "DECLARED_TRANSFORM_FIT_SCOPE_NOT_EXECUTION_ATTESTATION",
            "planned_transforms": len(expected), "observed_transforms": len(seen),
            "witnesses": witnesses}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--receipt-sha256", required=True)
    a = p.parse_args()
    try:
        r = audit(pinned(a.plan, a.plan_sha256), pinned(a.receipt, a.receipt_sha256))
    except (OSError, ValueError, RecursionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(r, sort_keys=True))
    return int(r["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
