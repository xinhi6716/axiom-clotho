#!/usr/bin/env python3
"""Derive conservative first-switch bins from pinned post-write observations.

The receipt declares externally certified common elapsed-second apertures
relative to the write origin. A known state is assumed observed at some one
time inside its closed aperture and persistent once switched. With switch
time T > 0, a negative observation implies T > aperture start; a positive
implies T <= aperture end. Nominal slot times do not replace actual time.
This is a necessary bound, not a certificate of joint chronology, clock
alignment, non-disturbing reads, or state persistence. Bin H means later
than the last horizon, not necessarily no switch.
"""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

MAX_BYTES = 1_000_000
MAX_HORIZONS = 256
MAX_SLOTS = 10000
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
BASIS = "EXTERNALLY_CERTIFIED_ELAPSED_SECONDS_FROM_WRITE_END"


def _parse(raw, pin):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    if sha256(raw).hexdigest() != pin:
        raise ValueError("receipt differs from external SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _named(value):
    return type(value) is str and NAME.fullmatch(value) is not None


def audit(policy_raw, outcomes_raw, *, expected_policy_sha256, expected_outcomes_sha256):
    policy = _parse(policy_raw, expected_policy_sha256)
    outcomes = _parse(outcomes_raw, expected_outcomes_sha256)
    if type(policy) is not dict or policy.keys() != {"time_basis", "horizons", "chips"}:
        raise ValueError("expected time basis, horizons and full initiated chip roster")
    if policy["time_basis"] != BASIS:
        raise ValueError("write-relative clock must be certified independently")
    grid = policy["horizons"]
    if type(grid) is not list or not 1 <= len(grid) <= MAX_HORIZONS:
        raise ValueError("expected 1..256 scoring horizons")
    h = list(map(number, grid))
    if h[0] <= 0 or any(b <= a for a, b in zip(h, h[1:])):
        raise ValueError("scoring horizons must be strictly increasing and positive")
    roster = policy["chips"]
    if type(roster) is not dict or not roster or any(not _named(key) for key in roster):
        raise ValueError("invalid full chip roster")
    if type(outcomes) is not dict or outcomes.keys() != {"chips"} or type(outcomes["chips"]) is not dict:
        raise ValueError("expected one outcome object with a chip mapping")
    if outcomes["chips"].keys() != roster.keys():
        raise ValueError("outcomes must preserve every initiated chip")
    assessed = absent = missing = total = 0
    by_chip = {}
    hold = False
    for chip, slots in sorted(roster.items()):
        if (type(slots) is not list or not slots or
                any(not _named(s) for s in slots) or len(set(slots)) != len(slots)):
            raise ValueError("every chip requires unique named planned slots")
        total += len(slots)
        if total > MAX_SLOTS:
            raise ValueError("slot roster exceeds resource cap")
        readings = outcomes["chips"][chip]
        if type(readings) is not dict or readings.keys() != set(slots):
            raise ValueError("outcomes must preserve exact planned slots")
        lower, upper = Fraction(0), None
        min_slot = max_slot = None
        known = unassessed = 0
        no_clock = []
        for slot in slots:
            r = readings[slot]
            if type(r) is not dict or r.keys() != {"state", "aperture"}:
                raise ValueError("expected a state and aperture for each slot")
            state, ap = r["state"], r["aperture"]
            if state not in ("NEGATIVE", "POSITIVE", "UNASSESSED"):
                raise ValueError("invalid state label")
            if ap is not None:
                if type(ap) is not list or len(ap) != 2:
                    raise ValueError("expected a closed elapsed-time aperture or null")
                left, right = map(number, ap)
                if not 0 <= left <= right:
                    raise ValueError("aperture must be ordered and post-write")
            if state == "UNASSESSED":
                unassessed += 1
            elif ap is None:
                no_clock.append(slot)
            else:
                known += 1
                if state == "NEGATIVE" and left > lower:
                    lower, min_slot = left, slot
                if state == "POSITIVE" and (upper is None or right < upper):
                    upper, max_slot = right, slot
        assessed += known + len(no_clock)
        absent += unassessed
        missing += len(no_clock)
        status = ("HOLD_CONTRADICTORY_TIMED_STATES" if upper is not None and lower >= upper else
                  "HOLD_ASSESSED_WITHOUT_CLOCK" if no_clock else
                  "BOUNDED" if known else "FULL_SUPPORT_NO_ASSESSED_STATE")
        blocked = status.startswith("HOLD")
        hold |= blocked
        by_chip[chip] = {
            "status": status, "planned_slots": len(slots), "unassessed_slots": unassessed,
            "assessed_without_clock_slots": no_clock,
            "switch_time_exclusive_lower_s": str(lower),
            "switch_time_inclusive_upper_s": None if upper is None else str(upper),
            "lower_witness_slot": min_slot, "upper_witness_slot": max_slot,
            "earliest_index": None if blocked else bisect_right(h, lower),
            "latest_index": None if blocked else len(h) if upper is None else bisect_left(h, upper),
        }
    return {
        "scope": "CONSERVATIVE_PERSISTENT_SWITCH_BINS_FROM_EXTERNAL_WRITE_RELATIVE_APERTURES",
        "status": "HOLD" if hold else "BRACKETS_READY",
        "policy_sha256": expected_policy_sha256, "outcomes_sha256": expected_outcomes_sha256,
        "horizons": list(map(str, h)), "planned_slots": total, "assessed_slots": assessed,
        "unassessed_slots": absent, "assessed_without_clock_slots": missing,
        "chips": by_chip,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "outcomes"):
        parser.add_argument(name, type=Path)
        parser.add_argument("--expected-" + name + "-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as p, args.outcomes.open("rb") as o:
            data = audit(p.read(MAX_BYTES+1), o.read(MAX_BYTES+1),
                         expected_policy_sha256=args.expected_policy_sha256,
                         expected_outcomes_sha256=args.expected_outcomes_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"switch-clock bracket unavailable: {exc}\n")
    print(json.dumps(data, sort_keys=True))
    return int(data["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
