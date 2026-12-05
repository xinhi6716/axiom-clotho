#!/usr/bin/env python3
"""Audit conditional passive bias transfer on a frozen scalar coordinate.

The declared function is L-Lipschitz in absolute coordinate distance, not
necessarily linear or monotone. The boxes are hard marginal bounds, not
probability intervals. Held boxes are checked jointly but never used as
anchors for predictions. A frozen held plan prevents silently omitting or
moving held captures. Use --require-held-plan for strict admission.
Identical scalar slew does not certify waveform
identity, timebase, reference plane, or the instrument's actual response.
Never use on stochastic SET events or across unmatched acquisition setups.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from .audit_route_analog_latency_contrast import identifier, interval
else:
    from audit_paired_current_dwell import number, unique_fields
    from audit_route_analog_latency_contrast import identifier, interval

MODEL = "PASSIVE_SHARED_LIPSCHITZ_BIAS"
METRIC = "ABSOLUTE_FROZEN_SCALAR_COORDINATE"
MAX_BYTES = 32768
MAX_ROWS = 64


def fields(row, names):
    if type(row) is not dict or row.keys() != set(names.split()):
        raise ValueError("invalid fields in passive transfer receipt")


def scope(row):
    fields(row, "coordinate_id setup_id reference_plane_id")
    return tuple(identifier(row[k]) for k in ("coordinate_id", "setup_id", "reference_plane_id"))


def observations(obj, used):
    if type(obj) is not list or len(obj) > MAX_ROWS:
        raise ValueError("invalid observation roster")
    out = []
    for row in obj:
        fields(row, "capture_id x bias")
        k = identifier(row["capture_id"])
        if k in used:
            raise ValueError("capture IDs must be distinct across calibration and hold")
        used.add(k)
        out.append((k, number(row["x"]), *interval(row["bias"])))
    return out


def compatible(rows, lipschitz):
    return all(lo - hi2 <= lipschitz * abs(x - y)
               for _, x, lo, _ in rows for _, y, _, hi2 in rows)


def support(rows, target, lipschitz):
    return (max(lo - lipschitz * abs(x - target) for _, x, lo, _ in rows),
            min(hi + lipschitz * abs(x - target) for _, x, _, hi in rows))


def as_strings(box):
    return list(map(str, box))


def audit(frozen, evaluation, *, require_held_plan=False):
    base = "model metric scope lipschitz anchors"
    has_plan = type(frozen) is dict and "held_plan" in frozen
    fields(frozen, base + (" held_plan" if has_plan else ""))
    fields(evaluation, "scope held target_a target_b")
    if frozen["model"] != MODEL or frozen["metric"] != METRIC:
        raise ValueError("unsupported passive bias model or metric")
    if scope(frozen["scope"]) != scope(evaluation["scope"]):
        raise ValueError("evaluation scope does not match frozen coordinate/setup/reference plane")
    L = number(frozen["lipschitz"])
    if L < 0:
        raise ValueError("Lipschitz constant must be nonnegative")
    ids = set()
    anchors = observations(frozen["anchors"], ids)
    if not anchors or not compatible(anchors, L):
        raise ValueError("missing or jointly inconsistent frozen anchors")
    # Freeze the denominator and each intended coordinate independently of
    # evaluation. Missing observations are not inferred to be compatible.
    plan = {}
    if has_plan:
        rows = frozen["held_plan"]
        if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS:
            raise ValueError("expected a bounded nonempty frozen held plan")
        for row in rows:
            fields(row, "capture_id x")
            k = identifier(row["capture_id"])
            if k in ids or k in plan:
                raise ValueError("frozen held plan capture IDs must be unique and independent of anchors")
            plan[k] = number(row["x"])
    held = observations(evaluation["held"], ids)
    seen = {k: x for k, x, _, _ in held}
    if has_plan:
        for k, x in seen.items():
            if k not in plan or x != plan[k]:
                raise ValueError("held capture or coordinate differs from frozen held plan")
    missing = sorted(plan.keys() - seen.keys())
    a = number(evaluation["target_a"])
    b = number(evaluation["target_b"])
    a0, a1 = support(anchors, a, L)
    b0, b1 = support(anchors, b, L)
    delta = L * abs(b - a)
    # Appending two point boxes makes pairwise compatibility sufficient.
    contrast = max(b0 - a1, -delta), min(b1 - a0, delta)
    hchecks = []
    for k, x, lo, hi in held:
        low, high = support(anchors, x, L)
        hchecks.append({"capture_id": k, "anchor_support": as_strings((low, high)),
                        "compatible_individually": max(lo, low) <= min(hi, high)})
    joint = None if not held else compatible(anchors + held, L)
    status = ("HOLD_HELD_CONTRADICTION" if joint is False else
              "HOLD_FROZEN_HELD_PLAN_MISSING" if require_held_plan and not has_plan else
              "HOLD_HELD_PLAN_INCOMPLETE" if missing else
              "HOLD_NO_HELD_REFERENCE" if joint is None else
              "HELD_COMPATIBLE_NOT_VALIDATED")
    return {"status": status, "model": MODEL, "metric": METRIC, "held_jointly_compatible": joint,
            "held_plan": {"expected": len(plan) if has_plan else None, "observed": len(seen),
                          "missing_capture_ids": missing if has_plan else None},
            "held": hchecks, "anchor_only_support": {
                "target_a": as_strings((a0, a1)), "target_b": as_strings((b0, b1)),
                "target_b_minus_a": as_strings(contrast)},
            "scope": "CONDITIONAL_HARD_BOUNDS_NOT_PHYSICAL_CALIBRATION"}


def inexact(_value):
    raise ValueError("numbers must be exact")


def pinned(path, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected lowercase SHA-256")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("receipt size or SHA-256 mismatch")
    return json.loads(raw, object_pairs_hook=unique_fields,
                      parse_float=inexact, parse_constant=inexact)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for what in ("frozen", "evaluation"):
        p.add_argument(what, type=Path)
        p.add_argument("--" + what + "-sha256", required=True)
    p.add_argument("--require-held-plan", action="store_true",
                   help="hold if frozen evidence lacks a predeclared held capture roster")
    args = p.parse_args(argv)
    try:
        result = audit(pinned(args.frozen, args.frozen_sha256),
                       pinned(args.evaluation, args.evaluation_sha256),
                       require_held_plan=args.require_held_plan)
    except (ValueError, OverflowError, OSError, RecursionError) as exc:
        p.exit(2, f"passive transfer unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "HELD_COMPATIBLE_NOT_VALIDATED")


if __name__ == "__main__":
    raise SystemExit(main())
