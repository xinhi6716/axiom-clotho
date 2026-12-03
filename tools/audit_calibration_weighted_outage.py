#!/usr/bin/env python3
"""Minimum exact additive source-loss cost for a target of newly uncovered offsets.

Pins independently declared critical offsets, probes, and positive integer fault
costs. Costs are scenario inputs, not probabilities or measured failure rates.
"""
import argparse
import csv
import json
from pathlib import Path
import re

if __package__:
    from .audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE, SOURCE_CAP, offset, pinned_rows, read_capped,
    )
else:
    from audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE, SOURCE_CAP, offset, pinned_rows, read_capped,
    )


COST = re.compile(r"[1-9][0-9]{0,8}")


def audit(critical_raw, critical_pin, probe_raw, probe_pin, cost_raw, cost_pin,
          radius, target):
    """Tie-break by fewer sources, then lexicographic source IDs."""
    radius = offset(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if type(target) is not int or not 1 <= target <= CRITICAL_CAP:
        raise ValueError("target must be a positive count within the critical roster cap")
    critical = sorted(offset(point) for point, in pinned_rows(
        critical_raw, critical_pin, ["critical_offset"], CRITICAL_CAP))
    if len(set(critical)) != len(critical):
        raise ValueError("duplicate numeric critical offset")

    probes = set()
    for point, source in pinned_rows(
            probe_raw, probe_pin, ["probe_offset", "source_id"], PROBE_CAP):
        probe = (offset(point), source)
        if not SOURCE.fullmatch(source) or probe in probes:
            raise ValueError("invalid source ID or duplicate numeric probe for a source")
        probes.add(probe)

    costs = {}
    for source, amount in pinned_rows(cost_raw, cost_pin, ["source_id", "loss_cost"], SOURCE_CAP):
        if not SOURCE.fullmatch(source) or not COST.fullmatch(amount) or source in costs:
            raise ValueError("invalid or duplicate cost source ID, or invalid positive integer cost")
        costs[source] = int(amount)
    if set(costs) != {source for _, source in probes}:
        raise ValueError("cost sources must match the probe source roster exactly")

    bits = {source: 1 << i for i, source in enumerate(sorted(costs))}
    coverage = []
    counts = [0] * (1 << len(bits))
    for x in critical:
        mask = 0
        for observed, source in probes:
            if abs(x - observed) <= radius:
                mask |= bits[source]
        coverage.append((x, mask))
        if mask:
            counts[mask] += 1
    for bit in bits.values():
        for mask in range(len(counts)):
            if mask & bit:
                counts[mask] += counts[mask ^ bit]

    def key(mask):
        names = tuple(source for source, bit in bits.items() if mask & bit)
        return sum(costs[name] for name in names), len(names), names

    witness = min((mask for mask, count in enumerate(counts) if count >= target),
                  key=key, default=None)
    minimum, _, sources = key(witness) if witness is not None else (None, None, None)
    return {
        "scope": "PINNED_CRITICAL_OFFSETS_ONE_ADDITIVE_COST_OUTAGE_NOT_PROBABILITY",
        "critical_offsets_sha256": critical_pin,
        "probe_sources_sha256": probe_pin,
        "source_loss_costs_sha256": cost_pin,
        "radius_exact": str(radius),
        "critical_offset_count": len(critical),
        "nominal_gap_offsets_exact": [str(x) for x, mask in coverage if not mask],
        "target_newly_lost_count": target,
        "maximum_possible_newly_lost_count": counts[-1],
        "target_reachable": witness is not None,
        "minimum_total_loss_cost": minimum,
        "witness_lost_sources": list(sources) if sources is not None else None,
        "witness_newly_lost_offsets_exact": [
            str(x) for x, mask in coverage if mask and mask & witness == mask
        ] if witness is not None else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("critical-offsets", "probes", "loss-costs"):
        parser.add_argument(f"--{role}", type=Path, required=True)
        parser.add_argument(f"--{role}-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--target-newly-lost", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_capped(args.critical_offsets), args.critical_offsets_sha256,
                       read_capped(args.probes), args.probes_sha256,
                       read_capped(args.loss_costs), args.loss_costs_sha256,
                       args.radius, args.target_newly_lost)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"weighted outage audit unavailable: {error}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
