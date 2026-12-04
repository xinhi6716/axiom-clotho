#!/usr/bin/env python3
"""Sharp detected-flag contrasts for a frozen census of within-device pairs.

Each registered pair has exactly one scheduled short flag and long flag.
Unavailable flags can each be 0 or 1. Only the Cartesian completion set is
assumed: these are finite-roster identification bounds, not confidence
intervals, detector corrections, or evidence of randomization, carryover
control, exchangeability, or physical identity.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _pinned

MAX_PAIRS = 4096
DIRECTIONS = {(0, 0): "both_no", (1, 1): "both_yes",
              (0, 1): "long_only", (1, 0): "short_only"}


def _flag(flag):
    if flag is not None and (type(flag) is not int or flag not in (0, 1)):
        raise ValueError("flags must be exact integer 0 or 1, or null")
    return flag


def _bounds(short, long):
    return ((0 if long is None else long) - (1 if short is None else short),
            (1 if long is None else long) - (0 if short is None else short))


def _show(bounds):
    return [str(x) for x in bounds]


def _sign(bounds):
    lo, hi = bounds
    return ("POSITIVE" if lo > 0 else "NEGATIVE" if hi < 0
            else "ZERO" if lo == hi == 0 else "UNRESOLVED")


def evaluate(plan, evidence):
    _keys(plan, ("devices",))
    _keys(evidence, ("pairs",))
    devices, pairs = plan["devices"], evidence["pairs"]
    if type(devices) is not dict or not 1 <= len(devices) <= MAX_PAIRS:
        raise ValueError("expected a bounded nonempty device roster")
    if type(pairs) is not dict or len(pairs) > MAX_PAIRS:
        raise ValueError("expected a bounded evidence mapping")

    enrolled = {}
    for device, pair_ids in devices.items():
        _id(device)
        if type(pair_ids) is not list or not 1 <= len(pair_ids) <= MAX_PAIRS - len(enrolled):
            raise ValueError("each device needs a nonempty bounded pair roster")
        for pair_id in pair_ids:
            _id(pair_id)
            if pair_id in enrolled:
                raise ValueError("pair identifier reused")
            enrolled[pair_id] = device
    for pair_id, row in pairs.items():
        _id(pair_id)
        _keys(row, ("device", "short", "long"))
        device = _id(row["device"])
        if enrolled.get(pair_id) != device:
            raise ValueError("unregistered or misattributed pair")
        _flag(row["short"])
        _flag(row["long"])

    details = {}
    pooled = [0, 0]
    equal_device = [Fraction(0), Fraction(0)]
    complete = 0
    for device, pair_ids in sorted(devices.items()):
        pair_details = {}
        sums = [0, 0]
        counts = dict.fromkeys(DIRECTIONS.values(), 0)
        for pair_id in pair_ids:
            observed = pairs.get(pair_id)
            short = None if observed is None else observed["short"]
            long = None if observed is None else observed["long"]
            bounds = _bounds(short, long)
            pair_details[pair_id] = {
                "short": short, "long": long, "evidence_present": observed is not None,
                "long_minus_short_bounds": _show(bounds),
            }
            if short is not None and long is not None:
                counts[DIRECTIONS[short, long]] += 1
            for k, endpoint in enumerate(bounds):
                sums[k] += endpoint
        n = len(pair_ids)
        n_complete = sum(counts.values())
        device_bounds = [Fraction(x, n) for x in sums]
        details[device] = {
            "planned_pairs": n, "complete_pairs": n_complete,
            "discordance": counts, "pairs": pair_details,
            "long_minus_short_bounds": _show(device_bounds),
            "sign": _sign(device_bounds),
        }
        complete += n_complete
        for k in (0, 1):
            pooled[k] += sums[k]
            equal_device[k] += device_bounds[k]

    pooled_bounds = [Fraction(x, len(enrolled)) for x in pooled]
    equal_bounds = [x / len(devices) for x in equal_device]
    pooled_sign, equal_sign = _sign(pooled_bounds), _sign(equal_bounds)
    return {
        "scope": "FROZEN_WITHIN_DEVICE_PAIRED_DETECTED_FLAGS_CARTESIAN_COMPLETIONS",
        "status": "COMPLETE" if complete == len(enrolled) else "INCOMPLETE",
        "planned_devices": len(devices), "planned_pairs": len(enrolled),
        "complete_pairs": complete, "devices": details,
        "equal_device_long_minus_short_bounds": _show(equal_bounds),
        "pooled_pair_long_minus_short_bounds": _show(pooled_bounds),
        "equal_device_sign": equal_sign, "pooled_pair_sign": pooled_sign,
        "uniform_estimand_conflict": {pooled_sign, equal_sign} == {"NEGATIVE", "POSITIVE"},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "evidence"):
        ap.add_argument(name, type=Path)
        ap.add_argument(f"--expected-{name}-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        result = evaluate(_pinned(args.plan, args.expected_plan_sha256),
                          _pinned(args.evidence, args.expected_evidence_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    result.update(plan_sha256=args.expected_plan_sha256,
                  evidence_sha256=args.expected_evidence_sha256)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
