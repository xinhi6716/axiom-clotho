#!/usr/bin/env python3
"""Separate worst action cost from opportunity regret for one fixed recovery plan.

Costs in each declared world are coherent and additive. Every comparator is a
fixed plan that covers all outage scenarios; the hindsight comparator observes
only the cost world, never an individual outage. This is not a probability or
authorization to act.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_calibration_recovery_plan import MAX_BYTES, MAX_COST, PIN, audit as fixed_audit, mapping, unique_members
else:
    from audit_calibration_recovery_plan import MAX_BYTES, MAX_COST, PIN, audit as fixed_audit, mapping, unique_members

MAX_COST_WORLDS = 16


def audit(raw, expected_policy_sha256, cost_raw, expected_cost_sha256):
    fixed = fixed_audit(raw, expected_policy_sha256)
    if type(cost_raw) is not bytes or len(cost_raw) > MAX_BYTES:
        raise ValueError("expected bounded cost-world bytes")
    if (type(expected_cost_sha256) is not str or PIN.fullmatch(expected_cost_sha256) is None
            or sha256(cost_raw).hexdigest() != expected_cost_sha256):
        raise ValueError("cost-world byte SHA-256 does not match external pin")
    costs = json.loads(cost_raw.decode("utf-8"), object_pairs_hook=unique_members)
    worlds = mapping(costs, MAX_COST_WORLDS, "cost worlds")
    policy = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_members)
    ids = sorted(policy["actions"])
    for world in worlds:
        row = costs[world]
        if not isinstance(row, dict) or row.keys() != policy["actions"].keys():
            raise ValueError("every cost world needs exactly the declared action roster")
        if any(type(x) is not int or not 0 < x <= MAX_COST for x in row.values()):
            raise ValueError("each cost must be a positive bounded integer")

    result = {
        "scope": "EXACT_FIXED_FULL_COVERAGE_COST_WORLD_REGRET",
        "policy_sha256": expected_policy_sha256,
        "cost_worlds_sha256": expected_cost_sha256,
        "decision": fixed["decision"],
        "unrecoverable_scenario_targets": fixed["unrecoverable_scenario_targets"],
        "worldwise_best_fixed_plans": [],
        "minimax_cost": None, "minimax_regret": None,
    }
    if fixed["minimum_cost"] is None:
        return result

    target_sets = {key: set(v) for key, v in policy["targets"].items()}
    pending = [(s, t) for s, initial in sorted(policy["scenarios"].items())
               for t, sources in sorted(target_sets.items()) if sources.isdisjoint(initial)]
    masks = [sum(1 << j for j, (s, t) in enumerate(pending)
                 if not target_sets[t].isdisjoint(policy["actions"][a]["restores"][s])) for a in ids]
    vectors = [tuple(costs[w][a] for w in worlds) for a in ids]
    full = (1 << len(pending)) - 1
    suffix = [0] * (len(ids) + 1)
    for i in range(len(ids) - 1, -1, -1):
        suffix[i] = suffix[i + 1] | masks[i]

    def plans(i, mask, chosen, vector):
        # Strictly positive costs per world: any strict superset of a feasible
        # plan costs strictly more in every world, including after subtraction
        # of each world's common comparator. It cannot attain either optimum.
        if mask == full:
            yield chosen, vector
        elif mask | suffix[i] == full:
            yield from plans(i + 1, mask, chosen, vector)
            if masks[i] & ~mask:
                yield from plans(i + 1, mask | masks[i], chosen + (ids[i],),
                                 tuple(x + y for x, y in zip(vector, vectors[i])))

    def all_plans():
        return plans(0, 0, (), (0,) * len(worlds))

    best = [None] * len(worlds)
    for chosen, vector in all_plans():
        for i, cost in enumerate(vector):
            item = (cost, len(chosen), chosen)
            if best[i] is None or item < best[i]:
                best[i] = item
    result["worldwise_best_fixed_plans"] = [
        {"world": w, "cost": item[0], "witness_action_ids": list(item[2])}
        for w, item in zip(worlds, best)]

    optimum = {}
    for chosen, vector in all_plans():
        regrets = tuple(c - item[0] for c, item in zip(vector, best))
        for key, vals in (("minimax_cost", vector), ("minimax_regret", regrets)):
            score = max(vals)
            prev = optimum.get(key)
            if prev is not None and score > prev["objective"]:
                continue
            count = 1 if prev is None or score < prev["objective"] else prev["optimal_plan_count"] + 1
            if prev is not None and score == prev["objective"] and (
                    len(prev["witness_action_ids"]), prev["witness_action_ids"]) <= (len(chosen), list(chosen)):
                prev["optimal_plan_count"] = count
                continue
            optimum[key] = {
                "objective": score, "optimal_plan_count": count,
                "witness_action_ids": list(chosen),
                "attaining_worlds": [w for w, v in zip(worlds, vals) if v == score],
                "cost_by_world": dict(zip(worlds, vector)),
                "regret_by_world": dict(zip(worlds, regrets)),
            }
    result.update(optimum)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("cost_worlds", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--expected-cost-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as p, args.cost_worlds.open("rb") as c:
            output = audit(p.read(MAX_BYTES + 1), args.expected_policy_sha256,
                           c.read(MAX_BYTES + 1), args.expected_cost_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"fixed calibration regret unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(output, sort_keys=True))
    return int(output["decision"] == "NO_FIXED_PLAN")


if __name__ == "__main__":
    raise SystemExit(main())
