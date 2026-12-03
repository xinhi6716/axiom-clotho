#!/usr/bin/env python3
"""Audit a fixed calibration purchase against world-aware successful portfolios.

Input: {"targets":["device"], "worlds":{"world":{"check":{
"cost":3,"successful":true,"covers":["device"]}}}}. Each world declares
the same checks and a nonnegative integer cost per check in shared units.
A failed check contributes no coverage but still costs money if committed
before the world is known. Hindsight may select only successful checks.
The result assesses pinned worlds, not probabilities or physical efficacy.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_calibration_recovery_plan import (
        MAX_ACTIONS, MAX_BYTES, MAX_COST, MAX_TARGETS, PIN,
        mapping, names, unique_members,
    )
else:
    from audit_calibration_recovery_plan import (
        MAX_ACTIONS, MAX_BYTES, MAX_COST, MAX_TARGETS, PIN,
        mapping, names, unique_members,
    )

MAX_WORLDS = 16


def audit(raw, pin):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded policy bytes")
    if not isinstance(pin, str) or not PIN.fullmatch(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError("policy SHA-256 does not match external pin")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_members)
    if not isinstance(doc, dict) or doc.keys() != {"targets", "worlds"}:
        raise ValueError("expected targets and worlds")
    targets = sorted(names(doc["targets"], MAX_TARGETS, "targets"))
    if not targets:
        raise ValueError("target roster cannot be empty")
    target_bits = {name: 1 << k for k, name in enumerate(targets)}
    world_ids = mapping(doc["worlds"], MAX_WORLDS, "worlds")
    action_ids = mapping(doc["worlds"][world_ids[0]], MAX_ACTIONS, "actions", allow_empty=True)
    full = (1 << len(targets)) - 1
    profiles = {}
    for world in world_ids:
        actions = doc["worlds"][world]
        if not isinstance(actions, dict) or actions.keys() != set(action_ids):
            raise ValueError("each world needs the identical check roster")
        row = []
        failed = 0
        for k, action in enumerate(action_ids):
            spec = actions[action]
            if not isinstance(spec, dict) or spec.keys() != {"cost", "successful", "covers"}:
                raise ValueError("expected cost, successful, and covers")
            cost, successful = spec["cost"], spec["successful"]
            if type(cost) is not int or not 0 <= cost <= MAX_COST or type(successful) is not bool:
                raise ValueError("invalid cost or successful flag")
            covers = names(spec["covers"], MAX_TARGETS, "covered targets")
            if not covers <= target_bits.keys() or (not successful and covers):
                raise ValueError("unknown targets or nonempty coverage for a failed check")
            row.append((cost, sum(target_bits[t] for t in covers)))
            if not successful:
                failed |= 1 << k
        profiles[world] = (row, failed)

    count = 1 << len(action_ids)
    costs = {}
    feasible = bytearray([1]) * count
    comparator = {}

    def plan(mask):
        return [action for k, action in enumerate(action_ids) if mask & (1 << k)]

    for world, (row, failed) in profiles.items():
        world_costs = [0] * count
        cover = [0] * count
        best = None
        for mask in range(1, count):
            low = mask & -mask
            previous = mask ^ low
            cost, bits = row[low.bit_length() - 1]
            world_costs[mask] = world_costs[previous] + cost
            cover[mask] = cover[previous] | bits
            if cover[mask] != full:
                feasible[mask] = 0
            elif not mask & failed:
                key = (world_costs[mask], mask.bit_count())
                if best is None or key <= best[0]:
                    ids = plan(mask)
                    if best is None or (key, ids) < best:
                        best = (key, ids)
        costs[world] = world_costs
        comparator[world] = (
            {"minimum_cost": best[0][0], "witness_checks": best[1]} if best is not None
            else {"minimum_cost": None, "witness_checks": None,
                  "uncovered_targets": [t for t in targets if not cover[-1] & target_bits[t]]}
        )
    out = {
        "scope": "FIXED_FAILURE_REGRET_OVER_PINNED_WORLD_SUCCESS_ONLY",
        "policy_sha256": pin, "decision": "WORLD_UNCOVERABLE",
        "same_world_success_only_benchmark": comparator, "robust_plan_count": 0,
        "minimax_regret": None, "regret_optimal_count": 0, "witness_checks": None,
        "witness_costs": None, "witness_regrets": None, "binding_worlds": [],
    }
    if any(x["minimum_cost"] is None for x in comparator.values()):
        return out
    optimum = None
    optimum_count = 0
    witness = None
    for mask in range(1, count):
        if not feasible[mask]:
            continue
        out["robust_plan_count"] += 1
        regrets = {w: costs[w][mask] - comparator[w]["minimum_cost"] for w in world_ids}
        score = max(regrets.values())
        if optimum is None or score < optimum:
            optimum, optimum_count = score, 0
            witness = None
        if score == optimum:
            optimum_count += 1
            key = (mask.bit_count(), plan(mask))
            if witness is None or key < witness:
                witness = key
                out.update(witness_checks=key[1],
                           witness_costs={w: costs[w][mask] for w in world_ids},
                           witness_regrets=regrets,
                           binding_worlds=[w for w in world_ids if regrets[w] == score])
    out.update(decision="ROBUST_PLAN_FOUND", minimax_regret=optimum,
               regret_optimal_count=optimum_count)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as file:
            output = audit(file.read(MAX_BYTES + 1), args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"calibration failure regret unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(output, sort_keys=True))
    return int(output["decision"] != "ROBUST_PLAN_FOUND")


if __name__ == "__main__":
    raise SystemExit(main())
