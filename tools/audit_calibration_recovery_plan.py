#!/usr/bin/env python3
"""Audit one fixed calibration recovery plan across declared coherent scenarios.

A target is covered by any declared supporting source. Each action adds
scenario-dependent sources, never removes a source; no prerequisites or
interactions between actions are inferred. Costs are additive integer units.
The guarantee is only over the enumerated scenarios and declared effects;
it is not a probability, physical calibration verification, or a repair.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

MAX_BYTES = 1_000_000
MAX_ACTIONS = 16
MAX_SCENARIOS = 32
MAX_TARGETS = 64
MAX_SOURCES = 64
MAX_COST = 10**12
NAME = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
PIN = re.compile(r"[0-9a-f]{64}")


def unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object field")
        result[key] = value
    return result


def names(values, limit, what):
    if (not isinstance(values, list) or len(values) > limit
            or any(not isinstance(v, str) or NAME.fullmatch(v) is None for v in values)
            or len(values) != len(set(values))):
        raise ValueError(f"{what} must be a bounded list of distinct identifiers")
    return set(values)


def mapping(obj, limit, what, *, allow_empty=False):
    if not isinstance(obj, dict):
        raise ValueError(f"{what} must be an object")
    ordered = sorted(names(list(obj), limit, what))
    if not ordered and not allow_empty:
        raise ValueError(f"{what} cannot be empty")
    return ordered


def audit(raw, expected_policy_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded policy bytes")
    if (not isinstance(expected_policy_sha256, str)
            or PIN.fullmatch(expected_policy_sha256) is None
            or sha256(raw).hexdigest() != expected_policy_sha256):
        raise ValueError("policy byte SHA-256 does not match external pin")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_members)
    if not isinstance(doc, dict) or doc.keys() != {"sources", "targets", "scenarios", "actions"}:
        raise ValueError("invalid calibration recovery policy fields")
    sources = names(doc["sources"], MAX_SOURCES, "sources")
    if not sources:
        raise ValueError("sources cannot be empty")

    def source_ref(value):
        result = names(value, MAX_SOURCES, "source references")
        if not result <= sources:
            raise ValueError("unknown referenced source")
        return result

    targets = {key: source_ref(doc["targets"][key])
               for key in mapping(doc["targets"], MAX_TARGETS, "targets")}
    initial = {key: source_ref(doc["scenarios"][key])
               for key in mapping(doc["scenarios"], MAX_SCENARIOS, "scenarios")}
    action_ids = mapping(doc["actions"], MAX_ACTIONS, "actions", allow_empty=True)
    actions = {}
    for key in action_ids:
        spec = doc["actions"][key]
        if not isinstance(spec, dict) or spec.keys() != {"cost", "restores"}:
            raise ValueError("invalid action fields")
        cost = spec["cost"]
        if type(cost) is not int or not 0 < cost <= MAX_COST:
            raise ValueError("each action needs a positive bounded integer cost")
        restored = spec["restores"]
        if not isinstance(restored, dict) or restored.keys() != initial.keys():
            raise ValueError("each action needs exactly the declared scenario roster")
        actions[key] = (cost, {sc: source_ref(restored[sc]) for sc in initial})

    pending = [(sc, target) for sc in initial for target, supported in targets.items()
               if not (initial[sc] & supported)]
    full = (1 << len(pending)) - 1
    cover = [
        sum(1 << j for j, (sc, target) in enumerate(pending)
            if restored[sc] & targets[target])
        for _, restored in actions.values()
    ]
    suffix = [0] * (len(cover) + 1)
    for k in range(len(cover) - 1, -1, -1):
        suffix[k] = suffix[k + 1] | cover[k]
    report = {
        "scope": "PINNED_MONOTONE_RECOVERY_OVER_DECLARED_SCENARIOS_ONLY",
        "policy_sha256": expected_policy_sha256,
        "scenario_count": len(initial), "target_count": len(targets),
        "initially_uncovered_count": len(pending),
        "targets_with_no_declared_support": [t for t, sources in targets.items() if not sources],
        "decision": "NO_FIXED_PLAN",
        "unrecoverable_scenario_targets": [
            {"scenario": sc, "target": target}
            for j, (sc, target) in enumerate(pending) if not suffix[0] & (1 << j)
        ],
        "minimum_cost": None, "minimum_cost_plan_count": 0,
        "witness_action_ids": None, "witness_support": None,
    }
    if suffix[0] != full:
        return report

    # Branch and bound by cost and suffix coverage. Costs >0 mean a feasible
    # partial subset can never tie with its own strict superset.
    best = sum(cost for cost, _ in actions.values()) + 1
    best_count = 0
    witness = ()

    def search(k, coverage, cost, subset):
        nonlocal best, best_count, witness
        if cost > best or (coverage | suffix[k]) != full:
            return
        if coverage == full:
            if cost < best:
                best, best_count, witness = cost, 1, subset
            else:
                best_count += 1
                if (len(subset), subset) < (len(witness), witness):
                    witness = subset
            return
        if cost == best:
            return
        search(k + 1, coverage, cost, subset)
        if cover[k] & ~coverage:
            action = action_ids[k]
            search(k + 1, coverage | cover[k], cost + actions[action][0], subset + (action,))

    search(0, 0, 0, ())
    support = []
    for sc, target in pending:
        for key in witness:
            choices = actions[key][1][sc] & targets[target]
            if choices:
                support.append({"scenario": sc, "target": target,
                                "action": key, "restored_source": min(choices)})
                break
    report.update(decision="FIXED_PLAN_EXISTS", minimum_cost=best,
                  minimum_cost_plan_count=best_count, witness_action_ids=list(witness),
                  witness_support=support)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.policy.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        result = audit(raw, args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"calibration recovery plan unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"] == "NO_FIXED_PLAN")


if __name__ == "__main__":
    raise SystemExit(main())
