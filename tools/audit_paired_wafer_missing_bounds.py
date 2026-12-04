#!/usr/bin/env python3
"""Sharp bounds for a fixed paired-wafer endpoint contrast with missing slots.

Freeze the full physical roster and common closed endpoint range externally.
Both JSON receipts must match supplied SHA-256 pins. Every planned repeat has
an outcome key; null explicitly means no recorded endpoint, not zero. Average
repeats equally within chip, chips equally within wafer, and pairs equally.
No randomness, missingness mechanism, or physical validity of the declared
bounds is inferred; this is not a p-value or confidence interval.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from . import audit_wafer_paired_randomization as wafer
else:
    import audit_wafer_paired_randomization as wafer


def _receipt(raw, expected, name):
    if type(raw) is not bytes or not 0 < len(raw) <= wafer.MAX_BYTES:
        raise ValueError(f"require a nonempty bounded {name} receipt")
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{name} differs from external SHA-256")
    return wafer._parse(raw)


def _roster(pairs):
    # Reuse the canonical roster validator, not the assignment assertion or
    # statistical test. This endpoint-bounds audit has no assignment premise.
    design_shape = {"assignment": wafer.ASSIGNMENT, "alpha": "1/2", "pairs": pairs}
    return wafer._design(design_shape)[2]


def _arm(arm, values, low, high):
    chips = []
    missing = planned = 0
    for repeats in arm["chips"].values():
        recorded = [values[r] for r in repeats if values[r] is not None]
        unseen = len(repeats)-len(recorded)
        base = Fraction(0)
        for value in recorded:
            base = wafer._enforce_budget(base+value)
        chips.append(tuple(wafer._enforce_budget((base+unseen*end)/len(repeats))
                           for end in (low, high)))
        missing += unseen
        planned += len(repeats)
    bounds = tuple(wafer._mean(c[j] for c in chips) for j in (0, 1))
    return bounds, {"wafer_id": arm["wafer_id"], "chip_count": len(chips),
                    "planned_slots": planned, "missing_slots": missing,
                    "endpoint_mean_bounds": list(map(str, bounds))}


def audit(policy_raw, outcomes_raw, *, expected_policy_sha256, expected_outcomes_sha256):
    policy = _receipt(policy_raw, expected_policy_sha256, "policy")
    wafer._fields(policy, {"endpoint_bounds", "pairs"})
    endpoints = policy["endpoint_bounds"]
    if not isinstance(endpoints, list) or len(endpoints) != 2:
        raise ValueError("expected two exact endpoint bounds")
    low, high = map(wafer.number, endpoints)
    if low > high:
        raise ValueError("endpoint bounds are reversed")
    pairs = policy["pairs"]
    roster = _roster(pairs)
    raw_outcomes = _receipt(outcomes_raw, expected_outcomes_sha256, "outcomes")
    if type(raw_outcomes) is not dict or raw_outcomes.keys() != roster:
        raise ValueError("outcomes must explicitly cover the full planned repeat roster")
    values = {}
    for slot, item in raw_outcomes.items():
        val = None if item is None else wafer.number(item)
        if val is not None and not low <= val <= high:
            raise ValueError("recorded outcome outside pinned endpoint bounds")
        values[slot] = val

    rows = []
    contrasts = []
    for pair_id, pair in sorted(pairs.items()):
        (al, ah), a = _arm(pair["candidate"], values, low, high)
        (bl, bh), b = _arm(pair["baseline"], values, low, high)
        bounds = (wafer._enforce_budget(al-bh), wafer._enforce_budget(ah-bl))
        contrasts.append(bounds)
        rows.append({"pair_id": pair_id, "candidate": a, "baseline": b,
                     "candidate_minus_baseline_bounds": list(map(str, bounds))})
    lower, upper = (wafer._mean(d[j] for d in contrasts) for j in (0, 1))
    missing = sum(v is None for v in values.values())
    # A candidate-side low and baseline-side high completion attains the
    # global lower endpoint, and vice versa. Slot IDs cannot recur.
    return {
        "scope": "SHARP_FROZEN_ROSTER_ENDPOINT_BOUNDS_NOT_RANDOMIZATION_OR_CONFIDENCE_INTERVAL",
        "policy_sha256": expected_policy_sha256, "outcomes_sha256": expected_outcomes_sha256,
        "endpoint_bounds": list(map(str, (low, high))),
        "aggregation": "EQUAL_REPEATS_WITHIN_CHIP_EQUAL_CHIPS_WITHIN_WAFER_EQUAL_PAIRED_DIFFERENCES",
        "status": "MISSING_OUTCOMES_BOUNDED" if missing else "COMPLETE_ROSTER",
        "planned_slots": len(values), "missing_slots": missing,
        "recorded_slots": len(values)-missing, "pair_count": len(rows), "pairs": rows,
        "candidate_minus_baseline_mean_bounds": list(map(str, (lower, upper))),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "outcomes"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as stream:
            policy = stream.read(wafer.MAX_BYTES+1)
        with args.outcomes.open("rb") as stream:
            outcomes = stream.read(wafer.MAX_BYTES+1)
        result = audit(policy, outcomes, expected_policy_sha256=args.expected_policy_sha256,
                       expected_outcomes_sha256=args.expected_outcomes_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired-wafer missing endpoint bounds unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
