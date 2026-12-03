#!/usr/bin/env python3
"""Optimize shared upfront calibration actions and bounded observed recourse.

The exact classes partition the declared scenarios. One plan is chosen
before observation, then one additional plan per observed class. Actions
add only declared support. Both stage caps and action eligibility are pinned;
the result neither validates the sensor nor prescribes physical repairs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_calibration_recovery_plan import (
        MAX_ACTIONS, MAX_BYTES, MAX_COST, MAX_SCENARIOS, PIN, audit as fixed_audit,
        mapping, names, unique_members)
else:
    from audit_calibration_recovery_plan import (
        MAX_ACTIONS, MAX_BYTES, MAX_COST, MAX_SCENARIOS, PIN, audit as fixed_audit,
        mapping, names, unique_members)


def _subsets(ids, actions, cov, cap):
    """Enumerate at most 2^len(ids) disjoint-stage subsets under the cap."""
    rows = [(0, 0, (), 0)]
    for action in sorted(ids):
        cost = actions[action]["cost"]
        rows += [(c+cost, count+1, selected+(action,), mask | cov[action])
                 for c, count, selected, mask in rows if c+cost <= cap]
    return sorted(rows)


def audit(policy_raw, expected_policy_sha256, recourse_raw, expected_recourse_sha256):
    if (not isinstance(recourse_raw, bytes) or len(recourse_raw) > MAX_BYTES
            or not isinstance(expected_recourse_sha256, str)
            or PIN.fullmatch(expected_recourse_sha256) is None
            or sha256(recourse_raw).hexdigest() != expected_recourse_sha256):
        raise ValueError("recourse byte SHA-256 does not match external pin")
    cfg = json.loads(recourse_raw.decode("utf-8"), object_pairs_hook=unique_members)
    if not isinstance(cfg, dict) or cfg.keys() != {
            "observation_classes", "upfront_actions", "recourse_actions",
            "upfront_budget", "recourse_budget"}:
        raise ValueError("invalid recourse policy fields")
    obs = cfg["observation_classes"]
    classes = {key: names(obs[key], MAX_SCENARIOS, "class scenario IDs")
               for key in mapping(obs, MAX_SCENARIOS, "observation classes")}
    flat = [sc for group in classes.values() for sc in group]
    if any(not group for group in classes.values()) or len(flat) != len(set(flat)):
        raise ValueError("observation classes must be nonempty and disjoint")
    up = names(cfg["upfront_actions"], MAX_ACTIONS, "upfront actions")
    late = names(cfg["recourse_actions"], MAX_ACTIONS, "recourse actions")
    up_cap, late_cap = cfg["upfront_budget"], cfg["recourse_budget"]
    if any(type(x) is not int or not 0 <= x <= MAX_COST*MAX_ACTIONS for x in (up_cap, late_cap)):
        raise ValueError("invalid nonnegative integer stage budget")

    # Reuse the original protocol/schema validation and unbounded infeasibility certificate.
    unbounded = fixed_audit(policy_raw, expected_policy_sha256)
    p = json.loads(policy_raw.decode("utf-8"), object_pairs_hook=unique_members)
    actions = p["actions"]
    if set(flat) != set(p["scenarios"]):
        raise ValueError("classes must exactly partition the scenarios")
    if up & late or up | late != set(actions):
        raise ValueError("stages must exactly partition the actions")
    report = {
        "scope": "PINNED_TWO_STAGE_MONOTONE_RECOVERY_NOT_SENSING_VALIDATION_OR_REPAIR",
        "policy_sha256": expected_policy_sha256, "recourse_sha256": expected_recourse_sha256,
        "upfront_budget": up_cap, "recourse_budget": late_cap,
        "unbounded_fixed_cost": unbounded["minimum_cost"],
        "unrecoverable_scenario_targets": unbounded["unrecoverable_scenario_targets"],
        "decision": "UNRECOVERABLE_SCENARIO" if unbounded["minimum_cost"] is None
                    else "NO_BUDGETED_PLAN",
        "minimum_worst_total_cost": None, "upfront_witness": None,
        "observation_class_witnesses": None,
    }
    if unbounded["minimum_cost"] is None:
        return report

    targets = {key: set(support) for key, support in p["targets"].items()}
    pending = [(sc, target) for sc, available in p["scenarios"].items()
               for target, support in targets.items() if not support.intersection(available)]
    covers = {key: sum(1 << j for j, (sc, target) in enumerate(pending)
                      if targets[target].intersection(act["restores"][sc]))
              for key, act in actions.items()}
    demands = {key: sum(1 << j for j, (sc, _) in enumerate(pending) if sc in members)
               for key, members in classes.items()}
    r_choices = _subsets(late, actions, covers, late_cap)
    best_key = None
    for x_cost, x_n, x_ids, x_cov in _subsets(up, actions, covers, up_cap):
        if best_key is not None and x_cost > best_key[0]:
            break
        selected = []
        for key, need in demands.items():
            left = need & ~x_cov
            y = next((row for row in r_choices if row[3] & left == left), None)
            if y is None:
                break
            selected.append((key, y[0], y[2]))
        if len(selected) != len(classes):
            continue
        total = x_cost + max(row[1] for row in selected)
        key = (total, x_cost, x_n, x_ids)
        if best_key is None or key < best_key:
            best_key = key
            report.update(
                decision="BUDGETED_PLAN_EXISTS", minimum_worst_total_cost=total,
                upfront_witness={"cost": x_cost, "action_ids": list(x_ids)},
                observation_class_witnesses=[
                    {"observation_class": name, "scenarios": sorted(classes[name]),
                     "cost": cost, "action_ids": list(ids)}
                    for name, cost, ids in selected])
    return report


def read(path):
    with path.open("rb") as handle:
        return handle.read(MAX_BYTES + 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("recourse", type=Path)
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--expected-recourse-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        out = audit(read(args.policy), args.expected_policy_sha256, read(args.recourse),
                    args.expected_recourse_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"budgeted calibration recourse unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(out["decision"] != "BUDGETED_PLAN_EXISTS")


if __name__ == "__main__":
    raise SystemExit(main())
