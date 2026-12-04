#!/usr/bin/env python3
"""Intersect exact common-offset constraints from paired channel landmarks.

Convention: drive-clock time = reference-clock time + offset. A landmark
must identify the same independently established physical event in both
channels, with its true time contained in both declared closed intervals.
Put timestamp-role and aperture effects in the bounds before using this
tool. Each difference interval supports an offset under the constant
translation model; all landmarks have to support the *same* offset.
This is exact for the supplied interval-only constraints, not a proof of
clock synchronization, negligible drift, or validity between landmarks.
The measured supports constrain landmark times only, not arbitrary future
measurement transfer.

CLI takes a separately pinned plan (all audit keys except landmarks) and
receipt (only landmarks), preserving independently frozen enrollment.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, budget, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, budget, number, unique_fields


PLAN = {"prior_offset_s", "drive_support_s", "reference_support_s", "landmark_ids"}
FIELDS = {"landmark_id", "drive_time_s", "reference_time_s"}
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
MAX_LANDMARKS = 4096
SCOPE = "CONSTANT_REFERENCE_TO_DRIVE_TRANSLATION_CONDITIONAL_ON_INTERVALS"


def _bound(obj, label):
    if type(obj) is not list or len(obj) != 2:
        raise ValueError(f"expected a closed {label} interval")
    a, b = map(number, obj)
    if a > b:
        raise ValueError(f"reversed {label} interval")
    return a, b


def _name(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError("invalid landmark ID")
    return value


def _out(a, b):
    return [str(a), str(b)] if a <= b else None


def audit(payload):
    """Return the exact feasible offset interval, or HOLD if it is empty."""
    if type(payload) is not dict or payload.keys() != PLAN | {"landmarks"}:
        raise ValueError("unexpected landmark certificate fields")
    prior = _bound(payload["prior_offset_s"], "prior offset")
    drive = _bound(payload["drive_support_s"], "drive support")
    ref = _bound(payload["reference_support_s"], "reference support")
    ids = payload["landmark_ids"]
    rows = payload["landmarks"]
    if (type(ids) is not list or not 1 <= len(ids) <= MAX_LANDMARKS
            or type(rows) is not list or len(rows) != len(ids)):
        raise ValueError("expected the complete bounded frozen landmark roster")
    roster = list(map(_name, ids))
    if len(set(roster)) != len(roster):
        raise ValueError("repeated landmark in frozen roster")
    seen = {}
    for row in rows:
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("unexpected paired landmark fields")
        key = _name(row["landmark_id"])
        if key in seen:
            raise ValueError("repeated observed landmark")
        d = _bound(row["drive_time_s"], "drive landmark")
        r = _bound(row["reference_time_s"], "reference landmark")
        if not (drive[0] <= d[0] <= d[1] <= drive[1] and ref[0] <= r[0] <= r[1] <= ref[1]):
            raise ValueError("landmark interval extends outside measured channel support")
        lo, hi = d[0]-r[1], d[1]-r[0]
        budget(lo, hi)
        seen[key] = lo, hi
    if set(seen) != set(roster):
        raise ValueError("observed landmarks differ from frozen roster")

    low = max(prior[0], *(seen[k][0] for k in roster))
    high = min(prior[1], *(seen[k][1] for k in roster))
    feasible = _out(low, high)
    return {
        "status": "CONSISTENT" if feasible is not None else "HOLD",
        "scope": SCOPE,
        "common_offset_s": feasible,
        "prior_offset_s": _out(*prior),
        # Endpoints retained separately even for an empty intersection.
        "tight_lower_s": str(low),
        "tight_upper_s": str(high),
        "lower_prior_binds": low == prior[0],
        "upper_prior_binds": high == prior[1],
        "lower_binding_landmark_ids": [k for k in roster if seen[k][0] == low],
        "upper_binding_landmark_ids": [k for k in roster if seen[k][1] == high],
        "landmarks": [
            {"landmark_id": key, "allowed_offset_s": _out(*seen[key]),
             "allowed_with_prior_s": _out(max(prior[0], seen[key][0]),
                                          min(prior[1], seen[key][1]))}
            for key in roster
        ],
    }


def _read_pin(path, expected):
    with path.open("rb") as f:
        blob = f.read(MAX_BYTES+1)
    if not 0 < len(blob) <= MAX_BYTES or sha256(blob).hexdigest() != expected:
        raise ValueError("receipt size or SHA-256 mismatch")
    return json.loads(blob.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-receipt-sha256", required=True)
    a = p.parse_args(argv)
    try:
        plan = _read_pin(a.plan, a.expected_plan_sha256)
        data = _read_pin(a.receipt, a.expected_receipt_sha256)
        if type(plan) is not dict or plan.keys() != PLAN:
            raise ValueError("invalid plan fields")
        if type(data) is not dict or data.keys() != {"landmarks"}:
            raise ValueError("invalid paired observation fields")
        result = audit({**plan, **data})
        result.update(plan_sha256=a.expected_plan_sha256, receipt_sha256=a.expected_receipt_sha256)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc), "common_offset_s": None}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "CONSISTENT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
