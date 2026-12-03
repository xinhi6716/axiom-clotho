#!/usr/bin/env python3
"""Audit worst-case calibration recovery with a declared outage observation.

An exact partition of coherent outage scenarios is observed before selecting
a recovery plan. Each observation class must use one action subset covering
all scenarios in that class. No probabilities, sensing cost/error, adaptive
follow-up decisions, or physical effects are inferred. Separate byte pins
bind both the underlying recovery model and the proposed observation rule.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_calibration_recovery_plan import (
        MAX_BYTES, MAX_SCENARIOS, PIN, audit as fixed_audit, mapping, names, unique_members)
else:
    from audit_calibration_recovery_plan import (
        MAX_BYTES, MAX_SCENARIOS, PIN, audit as fixed_audit, mapping, names, unique_members)


def audit(policy_raw, expected_policy_sha256, observation_raw, expected_observation_sha256):
    if (not isinstance(observation_raw, bytes) or len(observation_raw) > MAX_BYTES
            or not isinstance(expected_observation_sha256, str)
            or PIN.fullmatch(expected_observation_sha256) is None
            or sha256(observation_raw).hexdigest() != expected_observation_sha256):
        raise ValueError("observation byte SHA-256 does not match external pin")
    obs = json.loads(observation_raw.decode("utf-8"), object_pairs_hook=unique_members)
    groups = {k: tuple(sorted(names(obs[k], MAX_SCENARIOS, "observation class scenarios")))
              for k in mapping(obs, MAX_SCENARIOS, "observation classes")}
    flat = [s for members in groups.values() for s in members]
    if any(not members for members in groups.values()) or len(flat) != len(set(flat)):
        raise ValueError("observation classes must be nonempty and disjoint")

    fixed = fixed_audit(policy_raw, expected_policy_sha256)
    policy = json.loads(policy_raw.decode("utf-8"), object_pairs_hook=unique_members)
    if set(flat) != set(policy["scenarios"]):
        raise ValueError("observation classes must exactly partition the policy scenario roster")
    cache = {tuple(sorted(flat)): fixed}

    def assess(members):
        if members not in cache:
            projected = {
                "sources": policy["sources"],
                "targets": policy["targets"],
                "scenarios": {s: policy["scenarios"][s] for s in members},
                "actions": {
                    action: {"cost": spec["cost"],
                             "restores": {s: spec["restores"][s] for s in members}}
                    for action, spec in policy["actions"].items()
                },
            }
            raw = json.dumps(projected, sort_keys=True, separators=(",", ":")).encode("ascii")
            cache[members] = fixed_audit(raw, sha256(raw).hexdigest())
        return cache[members]

    def record(label, members):
        r = assess(members)
        return {"observation_class": label, "scenarios": list(members),
                "minimum_cost": r["minimum_cost"], "witness_action_ids": r["witness_action_ids"],
                "minimum_cost_plan_count": r["minimum_cost_plan_count"],
                "unrecoverable_scenario_targets": r["unrecoverable_scenario_targets"]}

    observed = [record(group, members) for group, members in groups.items()]
    perfect = [record(s, (s,)) for s in sorted(flat)]

    def max_cost(rows):
        costs = [r["minimum_cost"] for r in rows]
        return None if any(v is None for v in costs) else max(costs)

    f, o, p = fixed["minimum_cost"], max_cost(observed), max_cost(perfect)
    # With no repair interaction, the union of feasible classwise plans is a
    # feasible fixed plan. Observation affects cost but not recoverability.
    if len({v is None for v in (f, o, p)}) != 1 or (f is not None and not p <= o <= f):
        raise ValueError("inconsistent monotone-recovery comparison")
    return {
        "scope": "DECLARED_PARTITION_MINIMAX_RECOVERY_NOT_SENSING_VALIDATION_OR_PROBABILITY",
        "policy_sha256": expected_policy_sha256, "observation_sha256": expected_observation_sha256,
        "decision": "CONTINGENT_PLAN_EXISTS" if o is not None else "UNRECOVERABLE_SCENARIO",
        "fixed_worst_cost": f, "observed_worst_cost": o, "singleton_worst_cost": p,
        "observation_savings_vs_fixed": None if f is None else f - o,
        "residual_cost_vs_singleton": None if f is None else o - p,
        "fixed_witness_action_ids": fixed["witness_action_ids"],
        "observation_classes": observed, "singleton_scenarios": perfect,
    }


def read(path):
    with path.open("rb") as handle:
        return handle.read(MAX_BYTES + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--expected-observation-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        out = audit(read(args.policy), args.expected_policy_sha256, read(args.observation),
                    args.expected_observation_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"contingent calibration recovery unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(out["decision"] == "UNRECOVERABLE_SCENARIO")


if __name__ == "__main__":
    raise SystemExit(main())
