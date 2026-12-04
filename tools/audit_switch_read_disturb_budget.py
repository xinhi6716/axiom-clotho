#!/usr/bin/env python3
"""Check a planned extra read's conditional energy budget and aperture ledger.

The original read slots must be preserved verbatim as exact quantities. The
half-open occupied intervals [start,end) must be disjoint in each schedule.
The sum of |V| max times |I| max times duration max is an upper bound only
if the declared bounds hold over each read; it is not predicted consumption
or proof that a read does not disturb a device. No instrument is accessed.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BYTES = 1_000_000
MAX_SLOTS = 2048
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
FIELDS = {"slot_id", "aperture_s", "abs_voltage_max_v", "abs_current_max_a", "duration_max_s"}


def _interval(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError("expected two-element time interval")
    lo, hi = map(number, value)
    if lo >= hi:
        raise ValueError("time interval needs positive width")
    return lo, hi


def _ledger(value, horizon):
    if type(value) is not list or len(value) > MAX_SLOTS:
        raise ValueError("expected a bounded list of registered slots")
    slots = {}
    for obj in value:
        if type(obj) is not dict or obj.keys() != FIELDS:
            raise ValueError("each registered slot must have the exact fields, including explicit nulls")
        name = obj["slot_id"]
        if not isinstance(name, str) or ID.fullmatch(name) is None or name in slots:
            raise ValueError("invalid or repeated slot_id")
        if obj["aperture_s"] is None:
            aperture = None
        else:
            aperture = _interval(obj["aperture_s"])
            if aperture[0] < horizon[0] or aperture[1] > horizon[1]:
                raise ValueError("aperture is outside the common declared horizon")
        bounds = tuple(None if obj[k] is None else number(obj[k])
                       for k in ("abs_voltage_max_v", "abs_current_max_a", "duration_max_s"))
        if any(v is not None and v < 0 for v in bounds):
            raise ValueError("read bounds must be nonnegative")
        if aperture is not None and bounds[2] is not None and bounds[2] > aperture[1] - aperture[0]:
            raise ValueError("duration bound exceeds the declared occupied aperture")
        slots[name] = (aperture, bounds)
    return slots


def _bound(slots):
    total = Fraction(0)
    unknown = []
    for name, (_, (v, i, dt)) in sorted(slots.items()):
        if v is None or i is None or dt is None:
            unknown.append(name)
        else:
            total += v * i * dt
            budget(total)
    return total, unknown


def _schedule(slots, horizon, limit):
    known_apertures = sorted((ap[0], ap[1], name) for name, (ap, _) in slots.items() if ap is not None)
    missing = sorted(name for name, (ap, _) in slots.items() if ap is None)
    covered = Fraction(0)
    overlaps = []
    end = horizon[0]
    end_owner = None
    for lo, hi, name in known_apertures:
        if lo < end:
            overlaps.append([end_owner, name])
        covered += max(Fraction(0), hi - max(lo, end))
        budget(covered)
        if hi > end:
            end, end_owner = hi, name
    total, unknown = _bound(slots)
    status = ("HOLD_OVERLAPPING_APERTURES" if overlaps else
              "HOLD_UNKNOWN_APERTURE_OR_BOUND" if missing or unknown else
              "UPPER_BOUND_EXCEEDS_LIMIT" if total > limit else "WITHIN_DECLARED_UPPER_LIMIT")
    return {"status": status, "registered_slots": len(slots),
            "known_aperture_union_s": str(covered),
            "all_slot_aperture_union_s": None if missing else str(covered),
            "all_slot_aperture_coverage_fraction": None if missing else str(covered / (horizon[1]-horizon[0])),
            "overlap_witnesses": overlaps, "unknown_aperture_slots": missing,
            "known_slot_energy_upper_bound_j": str(total),
            "all_slot_energy_upper_bound_j": None if unknown else str(total),
            "unknown_energy_bound_slots": unknown}


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded nonempty protocol bytes")
    pin = sha256(raw).hexdigest()
    if pin != expected_sha256:
        raise ValueError("protocol differs from external SHA-256")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(doc) is not dict or doc.keys() != {"horizon_s", "energy_limit_j", "schedules"}:
        raise ValueError("expected a shared horizon, energy limit and schedules")
    horizon = _interval(doc["horizon_s"])
    limit = number(doc["energy_limit_j"])
    if horizon[0] < 0 or limit < 0:
        raise ValueError("horizon and energy limit must be nonnegative")
    schedules = doc["schedules"]
    if type(schedules) is not dict or schedules.keys() != {"baseline", "augmented"}:
        raise ValueError("expected baseline and augmented schedules")
    base, aug = (_ledger(schedules[x], horizon) for x in ("baseline", "augmented"))
    if any(aug.get(k) != v for k, v in base.items()):
        raise ValueError("augmented must preserve all baseline slot fields unchanged")
    added = {k: v for k, v in aug.items() if k not in base}
    if not added:
        raise ValueError("augmented schedule must add at least one registered slot")
    additional, unknown = _bound(added)
    plan = {x: _schedule(v, horizon, limit) for x, v in (("baseline", base), ("augmented", aug))}
    return {"scope": "PLANNED_READ_ENERGY_UPPER_BOUND_NOT_DEVICE_DISTURB_VALIDATION",
            "protocol_sha256": pin, "horizon_s": list(map(str, horizon)), "energy_limit_j": str(limit),
            "schedules": plan, "added_slots": sorted(added),
            "additional_energy_upper_bound_j": None if unknown else str(additional),
            "status": plan["augmented"]["status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.protocol.open("rb") as file:
            out = audit(file.read(MAX_BYTES+1), args.expected_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"read protocol budget unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return int(out["status"] != "WITHIN_DECLARED_UPPER_LIMIT")


if __name__ == "__main__":
    raise SystemExit(main())
