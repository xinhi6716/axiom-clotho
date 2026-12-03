#!/usr/bin/env python3
"""Minimum additional source outage cost for simultaneous pinned group quotas.

One coherent source set must reach each group's newly lost offset quota.
Groups can overlap; an offset is counted once in each group it belongs to.
No nominal gap or already lost point is credited as newly lost. Costs and
scenario multiplicities are declared deterministic quantities, not probabilities.
"""
import argparse
import csv
import json
from pathlib import Path
import re

if __package__:
    from .audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE_CAP, SOURCE, offset, pinned_rows, read_capped,
    )
    from .audit_calibration_weighted_outage import COST
else:
    from audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE_CAP, SOURCE, offset, pinned_rows, read_capped,
    )
    from audit_calibration_weighted_outage import COST

GROUP_CAP = 32
MEMBERSHIP_CAP = 8192
COUNT = re.compile(r"[1-9][0-9]{0,3}")


def audit(critical_raw, critical_pin, probe_raw, probe_pin, cost_raw, cost_pin,
          group_raw, group_pin, radius, *, known_failed=(), known_retained=()):
    radius = offset(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    critical = [offset(x) for x, in pinned_rows(
        critical_raw, critical_pin, ["critical_offset"], CRITICAL_CAP)]
    if len(set(critical)) != len(critical):
        raise ValueError("duplicate numeric critical offset")
    critical = set(critical)

    probes = set()
    for x, name in pinned_rows(probe_raw, probe_pin, ["probe_offset", "source_id"], PROBE_CAP):
        row = (offset(x), name)
        if not SOURCE.fullmatch(name) or row in probes:
            raise ValueError("invalid source name or duplicate numeric probe")
        probes.add(row)
    costs = {}
    for name, cost in pinned_rows(cost_raw, cost_pin, ["source_id", "loss_cost"], SOURCE_CAP):
        if not SOURCE.fullmatch(name) or not COST.fullmatch(cost) or name in costs:
            raise ValueError("invalid or duplicate source cost")
        costs[name] = int(cost)
    if costs.keys() != {s for _, s in probes}:
        raise ValueError("costs must exactly cover probe sources")

    def statuses(items):
        if not isinstance(items, (list, tuple)) or any(
                not isinstance(x, str) or x not in costs for x in items):
            raise ValueError("status conditions must name known sources")
        if len(items) != len(set(items)):
            raise ValueError("duplicate condition source")
        return set(items)

    failed, retained = statuses(known_failed), statuses(known_retained)
    if failed & retained:
        raise ValueError("failed and retained source sets must be disjoint")

    groups, quotas = {}, {}
    for group, x, quota_text in pinned_rows(
            group_raw, group_pin, ["group_id", "critical_offset", "min_newly_lost"], MEMBERSHIP_CAP):
        point = offset(x)
        if not SOURCE.fullmatch(group) or not COUNT.fullmatch(quota_text) or point not in critical:
            raise ValueError("invalid group, quota or membership outside critical roster")
        quota = int(quota_text)
        if quota != quotas.setdefault(group, quota):
            raise ValueError("each group must have one consistent quota")
        members = groups.setdefault(group, set())
        if point in members:
            raise ValueError("duplicate numeric membership in group")
        members.add(point)
    if len(groups) > GROUP_CAP or any(quotas[g] > len(members) for g, members in groups.items()):
        raise ValueError("too many groups or quota exceeds group membership")

    names = sorted(costs.keys() - failed - retained)
    bits = {name: 1 << i for i, name in enumerate(names)}
    size = 1 << len(names)
    coverage = {}
    gaps, already, safe = set(), set(), set()
    for point in sorted(critical):
        support = {s for probe, s in probes if abs(probe - point) <= radius}
        if not support:
            gaps.add(point)
        elif support <= failed:
            already.add(point)
        elif support & retained:
            safe.add(point)
        else:
            coverage[point] = sum(bits[s] for s in support - failed)

    feasible = [True] * size
    rows = []
    for group, members in sorted(groups.items()):
        counts = [0] * size
        quota = quotas[group]
        for point in members & coverage.keys():
            counts[coverage[point]] += 1
        for bit in bits.values():
            for mask in range(size):
                if mask & bit:
                    counts[mask] += counts[mask ^ bit]
        for mask, count in enumerate(counts):
            feasible[mask] &= count >= quota
        rows.append({
            "group_id": group, "critical_count": len(members), "min_newly_lost": quota,
            "nominal_gap_count": len(members & gaps),
            "already_lost_count": len(members & already),
            "protected_by_known_retained_count": len(members & safe),
            "max_possible_newly_lost": counts[-1],
        })

    witness = None
    best_cost = None
    ties = 0
    for mask, hit in enumerate(feasible):
        if not hit:
            continue
        striking = tuple(name for name in names if mask & bits[name])
        cost = sum(costs[name] for name in striking)
        if best_cost is None or cost < best_cost:
            best_cost, witness, ties = cost, striking, 1
        elif cost == best_cost:
            ties += 1
            if (len(striking), striking) < (len(witness), witness):
                witness = striking
    lost = None
    if witness is not None:
        mask = sum(bits[name] for name in witness)
        lost = {point for point, cover in coverage.items() if cover & mask == cover}
    for row in rows:
        row["witness_newly_lost_offsets_exact"] = (
            None if lost is None else [str(p) for p in sorted(lost & groups[row["group_id"]])])

    return {
        "scope": "PINNED_TARGET_QUOTAS_ONE_CONDITIONAL_COHERENT_OUTAGE_NOT_PROBABILITY",
        "critical_offsets_sha256": critical_pin, "probe_sources_sha256": probe_pin,
        "source_costs_sha256": cost_pin, "group_memberships_and_quotas_sha256": group_pin,
        "radius_exact": str(radius), "known_failed_sources": sorted(failed),
        "known_retained_sources": sorted(retained),
        "joint_target_reachable": best_cost is not None,
        "minimum_additional_loss_cost": best_cost, "minimum_cost_scenario_count": ties,
        "additional_failed_sources_witness": list(witness) if witness is not None else None,
        "groups": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("critical-offsets", "probes", "source-costs", "groups"):
        parser.add_argument(f"--{role}", type=Path, required=True)
        parser.add_argument(f"--{role}-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--known-failed", action="append", default=[])
    parser.add_argument("--known-retained", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        result = audit(
            read_capped(args.critical_offsets), args.critical_offsets_sha256,
            read_capped(args.probes), args.probes_sha256,
            read_capped(args.source_costs), args.source_costs_sha256,
            read_capped(args.groups), args.groups_sha256, args.radius,
            known_failed=args.known_failed, known_retained=args.known_retained,
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"target quorum outage unavailable: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
