#!/usr/bin/env python3
"""Count label changes between adjacent observed samples, not physical events.

A block's declared roster is in acquisition order. Clock stamps are actual
measurement times on that block's externally qualified clock (not schedule
times or nominal sweep durations). Only neighboring planned samples, both
QUALIFIED, with a positive time difference no greater than the frozen gap
cap contribute. Never bridge a missing/rejected slot or a block boundary.
Each reported time denominator is the sum of admitted differences, not the
total lab duration or physical time at risk. A changed label means at least
one change only if labels are correct; unchanged labels can hide changes.
No physical intensity, rate constant, or hazard is estimated.

CLI takes separate frozen plan {blocks} and readback {samples}, each pinned
to independent SHA-256. The hashes do not prove chronology or clock quality.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields, budget
else:
    from audit_paired_current_dwell import number, unique_fields, budget

LIMIT = 2_000_000
ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")


def _check_id(x):
    if type(x) is not str or not ID.fullmatch(x):
        raise ValueError("expected a nonblank bounded ID")
    return x


def _summary(planned, admitted, changes, time, rejected):
    status = "HOLD" if not admitted else "COMPLETE" if admitted == planned else "PARTIAL"
    return {
        "status": status, "planned_opportunities": planned, "admitted_opportunities": admitted,
        "unqualified_endpoint_opportunities": rejected[0], "over_gap_opportunities": rejected[1],
        "changed_labels": changes, "admitted_elapsed_s": str(time),
        "sampled_change_per_admitted_opportunity": str(Fraction(changes, admitted)) if admitted else None,
        "sampled_change_per_admitted_elapsed_s": str(changes / time) if admitted else None,
    }


def audit(payload):
    if type(payload) is not dict or payload.keys() != {"blocks", "samples"}:
        raise ValueError("expected frozen blocks and sample readback")
    blocks, samples = payload["blocks"], payload["samples"]
    if type(blocks) is not list or not 1 <= len(blocks) <= 256:
        raise ValueError("invalid block roster size")
    if type(samples) is not list or not 2 <= len(samples) <= 10_000:
        raise ValueError("invalid sample roster size")
    design, keys = {}, set()
    for row in blocks:
        if type(row) is not dict or row.keys() != {"block_id", "sample_ids", "max_gap_s"}:
            raise ValueError("invalid block fields")
        b = _check_id(row["block_id"])
        cap = number(row["max_gap_s"])
        roster = row["sample_ids"]
        if b in design or type(roster) is not list or not 2 <= len(roster) <= 10_000 or cap <= 0:
            raise ValueError("duplicate block, invalid roster or nonpositive gap cap")
        ids = [_check_id(x) for x in roster]
        if len(set(ids)) != len(ids) or len(keys) + len(ids) > 10_000:
            raise ValueError("duplicate planned sample or excessive total roster")
        design[b] = (ids, cap)
        keys.update((b, s) for s in ids)

    got = {}
    for row in samples:
        if type(row) is not dict or row.keys() != {"block_id", "sample_id", "status", "time_s", "label"}:
            raise ValueError("invalid sample row fields")
        key = (_check_id(row["block_id"]), _check_id(row["sample_id"]))
        if key not in keys or key in got:
            raise ValueError("unexpected or repeated sample identity")
        status, stamp, label = (row[k] for k in ("status", "time_s", "label"))
        if status == "QUALIFIED":
            if type(label) is not int or label not in (0, 1):
                raise ValueError("qualified sample needs a binary integer label")
            got[key] = number(stamp), label
        elif status in ("MISSING", "INVALID") and stamp is None and label is None:
            got[key] = None
        else:
            raise ValueError("unqualified samples must use null time and label")
    if got.keys() != keys:
        raise ValueError("readback must list every frozen sample, even when missing")

    total = [0, 0, 0, Fraction(), 0, 0]
    rows = []
    for b, (ids, cap) in design.items():
        entries = [got[b, s] for s in ids]
        known = [v[0] for v in entries if v is not None]
        if any(a >= z for a, z in zip(known, known[1:])):
            raise ValueError("qualified times must increase in frozen acquisition order")
        admitted = changes = missing = over = 0
        elapsed = Fraction()
        for a, z in zip(entries, entries[1:]):
            if a is None or z is None:
                missing += 1
                continue
            dt = z[0] - a[0]
            if dt > cap:
                over += 1
                continue
            admitted += 1
            elapsed += dt
            changes += a[1] != z[1]
            budget(elapsed)
        plan = len(entries) - 1
        rows.append({"block_id": b, **_summary(plan, admitted, changes, elapsed, (missing, over))})
        for i, value in enumerate((plan, admitted, changes, elapsed, missing, over)):
            total[i] += value
        budget(total[3])
    plan, admitted, changes, elapsed, missing, over = total
    pooled = _summary(plan, admitted, changes, elapsed, (missing, over))
    return {"scope": "SAMPLED_LABEL_CHANGES_ONLY_NOT_PHYSICAL_HAZARD",
            "status": "PASS" if pooled["status"] == "COMPLETE" else "HOLD",
            "blocks": rows, "pooled": pooled}


def _read(file, pin):
    with file.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if not 0 < len(raw) <= LIMIT or not SHA.fullmatch(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError("invalid byte size or external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("readback", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-readback-sha256", required=True)
    a = p.parse_args(argv)
    try:
        d, r = _read(a.plan, a.expected_plan_sha256), _read(a.readback, a.expected_readback_sha256)
        if type(d) is not dict or d.keys() != {"blocks"} or type(r) is not dict or r.keys() != {"samples"}:
            raise ValueError("expected separate plan and readback")
        result = audit({**d, **r})
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
