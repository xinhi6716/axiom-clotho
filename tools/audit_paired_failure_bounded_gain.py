#!/usr/bin/env python3
"""Paired candidate-minus-baseline loss bounds over every enrolled device.

Separately pin policy and outcomes. Policy JSON:
{effect_margin, devices:{device:{slot:{candidate:[lo,hi], baseline:[lo,hi],
delta:null | [lo,hi]}}}}. Outcomes JSON mirrors device/slot and contains
{candidate:number|null, baseline:number|null}. A null explicitly records an
unavailable arm loss. Smaller losses are better. A delta cap requires
independent scientific justification; this audit checks only consistency.

Weights are equal by device and then equal by planned slot within device.
Endpoints are sharp over the product of declared within-slot supports, not
a confidence interval, a missing-at-random estimate, or physical validation.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_wafer_paired_randomization import (
        IDENTIFIER, MAX_BYTES, MAX_ROWS, _fields, _mean, _parse, number,
    )
else:
    from audit_wafer_paired_randomization import (
        IDENTIFIER, MAX_BYTES, MAX_ROWS, _fields, _mean, _parse, number,
    )


def _receipt(raw, pin, name):
    doc = _parse(raw)
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"{name} differs from external SHA-256")
    return doc


def _interval(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError("expected two interval endpoints")
    low, high = map(number, value)
    if low > high:
        raise ValueError("interval endpoints are reversed")
    return low, high


def _bounds(policy, outcomes):
    _fields(policy, {"candidate", "baseline", "delta"})
    _fields(outcomes, {"candidate", "baseline"})
    bounds = {}
    for arm in ("candidate", "baseline"):
        low, high = _interval(policy[arm])
        if outcomes[arm] is not None:
            value = number(outcomes[arm])
            if not low <= value <= high:
                raise ValueError(f"observed {arm} outside pinned interval")
            low = high = value
        bounds[arm] = low, high
    cl, ch = bounds["candidate"]
    bl, bh = bounds["baseline"]
    raw_low, raw_high = cl - bh, ch - bl
    if policy["delta"] is None:
        low, high = raw_low, raw_high
    else:
        dl, dh = _interval(policy["delta"])
        low, high = max(raw_low, dl), min(raw_high, dh)
        if low > high:
            raise ValueError("joint delta and effective arm intervals have empty intersection")

    # Every d in [cl-bh, ch-bl] is attainable: c=max(cl,bl+d), b=c-d.
    def witness(delta):
        c = max(cl, bl + delta)
        return {"candidate": str(c), "baseline": str(c - delta)}

    missing = [arm for arm in ("candidate", "baseline") if outcomes[arm] is None]
    row = {"missing_arms": missing, "delta_bounds": [str(low), str(high)],
           "lower_tightened_by_delta": low > raw_low,
           "upper_tightened_by_delta": high < raw_high,
           "lower_completion": witness(low), "upper_completion": witness(high)}
    return (low, high), row


def _id(value):
    if type(value) is not str or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid device or slot ID")


def audit(policy_raw, outcomes_raw, *, expected_policy_sha256, expected_outcomes_sha256):
    policy = _receipt(policy_raw, expected_policy_sha256, "policy")
    outcomes = _receipt(outcomes_raw, expected_outcomes_sha256, "outcomes")
    _fields(policy, {"effect_margin", "devices"})
    margin = number(policy["effect_margin"])
    if margin < 0:
        raise ValueError("effect margin must be nonnegative")
    devices = policy["devices"]
    if type(devices) is not dict or not 1 <= len(devices) <= MAX_ROWS:
        raise ValueError("expected nonempty bounded device roster")
    _fields(outcomes, devices.keys())
    result_devices = {}
    device_bounds = []
    planned = complete = 0
    for did, slots in sorted(devices.items()):
        _id(did)
        if type(slots) is not dict or not slots:
            raise ValueError("every device needs a nonempty slot roster")
        planned += len(slots)
        if planned > MAX_ROWS:
            raise ValueError("excess planned slots")
        _fields(outcomes[did], slots.keys())
        details, supports = {}, []
        for sid, slot in sorted(slots.items()):
            _id(sid)
            bounds, detail = _bounds(slot, outcomes[did][sid])
            complete += not detail["missing_arms"]
            supports.append(bounds)
            details[sid] = detail
        db = tuple(_mean(b[i] for b in supports) for i in (0, 1))
        device_bounds.append(db)
        result_devices[did] = {"delta_mean_bounds": list(map(str, db)), "slots": details}

    low, high = (_mean(b[i] for b in device_bounds) for i in (0, 1))
    decision = ("CANDIDATE_BETTER" if high < -margin else
                "BASELINE_BETTER" if low > margin else "NO_CERTIFIED_ADVANTAGE")
    return {
        "scope": "EXACT_DECLARED_SUPPORT_NOT_CONFIDENCE_INTERVAL",
        "policy_sha256": expected_policy_sha256, "outcomes_sha256": expected_outcomes_sha256,
        "aggregation": "EQUAL_DEVICES_THEN_EQUAL_PLANNED_SLOTS",
        "device_count": len(devices), "planned_slots": planned,
        "complete_pair_slots": complete, "failed_pair_slots": planned - complete,
        "effect_margin": str(margin), "decision": decision,
        "candidate_minus_baseline_loss_bounds": [str(low), str(high)],
        "devices": result_devices,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("policy", "outcomes"):
        parser.add_argument(field, type=Path)
        parser.add_argument(f"--expected-{field}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as stream:
            policy = stream.read(MAX_BYTES + 1)
        with args.outcomes.open("rb") as stream:
            outcomes = stream.read(MAX_BYTES + 1)
        result = audit(policy, outcomes, expected_policy_sha256=args.expected_policy_sha256,
                       expected_outcomes_sha256=args.expected_outcomes_sha256)
    except (OSError, ValueError, RecursionError, ZeroDivisionError) as exc:
        print(f"paired model loss bounds unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
