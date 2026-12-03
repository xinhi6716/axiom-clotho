#!/usr/bin/env python3
"""Enumerate the exact fixed-recovery Pareto frontier: action count vs cost.

Counts include every distinct subset attaining its nondominated cost/count
point. The deterministic witness is the lexicographically first sorted subset.
All guarantees concern only the pinned coherent scenarios and declared effects.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .audit_calibration_recovery_plan import MAX_BYTES, audit as fixed_audit, unique_members
else:
    from audit_calibration_recovery_plan import MAX_BYTES, audit as fixed_audit, unique_members


def audit(raw, expected_policy_sha256):
    fixed = fixed_audit(raw, expected_policy_sha256)
    report = {
        "scope": "EXACT_FIXED_RECOVERY_FRONTIER_OVER_PINNED_SCENARIOS",
        "policy_sha256": expected_policy_sha256,
        "decision": fixed["decision"],
        "initially_uncovered_count": fixed["initially_uncovered_count"],
        "unrecoverable_scenario_targets": fixed["unrecoverable_scenario_targets"],
        "frontier": [],
    }
    if fixed["minimum_cost"] is None:
        return report

    policy = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_members)
    ids = sorted(policy["actions"])
    targets = {key: set(sources) for key, sources in sorted(policy["targets"].items())}
    pending = [
        (sc, target) for sc, initial in sorted(policy["scenarios"].items())
        for target, sources in targets.items() if not sources.intersection(initial)
    ]
    restores = {key: {sc: set(sources) for sc, sources in policy["actions"][key]["restores"].items()}
                for key in ids}
    masks = [sum(1 << j for j, (sc, target) in enumerate(pending)
                 if restores[key][sc] & targets[target]) for key in ids]
    costs = [policy["actions"][key]["cost"] for key in ids]
    full = (1 << len(pending)) - 1
    suffix = [0] * (len(ids) + 1)
    for k in range(len(ids) - 1, -1, -1):
        suffix[k] = suffix[k + 1] | masks[k]

    # A strict superset of a feasible subset is dominated because every cost is
    # positive. There is consequently no need to descend past full coverage.
    # A selected action adding no current coverage also makes any eventual
    # completed subset dominated by that identical subset without that action.
    by_count = {}

    def search(k, mask, cost, chosen):
        if mask == full:
            n = len(chosen)
            prior = by_count.get(n)
            if prior is None or cost < prior[0]:
                by_count[n] = (cost, 1, chosen)
            elif cost == prior[0]:
                by_count[n] = (cost, prior[1] + 1, min(chosen, prior[2]))
        elif mask | suffix[k] == full:
            search(k + 1, mask, cost, chosen)
            if masks[k] & ~mask:
                search(k + 1, mask | masks[k], cost + costs[k], chosen + (ids[k],))

    search(0, 0, 0, ())
    best = None
    for n, (cost, ties, ids_witness) in sorted(by_count.items()):
        if best is not None and cost >= best:
            continue
        best = cost
        witness = []
        for sc, target in pending:
            key = next(a for a in ids_witness if restores[a][sc] & targets[target])
            witness.append({"scenario": sc, "target": target, "action": key,
                            "restored_source": min(restores[key][sc] & targets[target])})
        report["frontier"].append({
            "action_count": n, "cost": cost, "point_plan_count": ties,
            "witness_action_ids": list(ids_witness), "witness_support": witness,
        })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as source:
            raw = source.read(MAX_BYTES + 1)
        result = audit(raw, args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"calibration recovery frontier unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"] == "NO_FIXED_PLAN")


if __name__ == "__main__":
    raise SystemExit(main())
