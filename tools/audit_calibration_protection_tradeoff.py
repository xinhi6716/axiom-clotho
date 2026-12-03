#!/usr/bin/env python3
"""Optimize retained pinned offsets under bounded immunity and coherent outages.

Every protection/outage pair is disjoint. An offset survives iff some covering
source survives; protection cannot repair nominal gaps and is assumed immune.
Counts are discrete, not interval widths, probabilities or measured reliability.
"""
import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE, SOURCE_CAP, offset, pinned_rows, read_capped,
    )
else:
    from audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE, SOURCE_CAP, offset, pinned_rows, read_capped,
    )


def audit(critical_raw, critical_pin, probes_raw, probes_pin, radius,
          max_protected, max_losses):
    """Return a minimax protection and one attaining coherent outage."""
    radius = offset(radius)
    if radius < 0 or any(type(k) is not int or not 0 <= k <= SOURCE_CAP
                         for k in (max_protected, max_losses)):
        raise ValueError("require nonnegative radius and integer budgets at most 12")
    points = sorted(offset(x) for x, in pinned_rows(
        critical_raw, critical_pin, ["critical_offset"], CRITICAL_CAP))
    if len(set(points)) != len(points):
        raise ValueError("duplicate numeric critical offset")
    probes = set()
    for x, name in pinned_rows(probes_raw, probes_pin, ["probe_offset", "source_id"], PROBE_CAP):
        item = offset(x), name
        if not SOURCE.fullmatch(name) or item in probes:
            raise ValueError("invalid source ID or duplicate numeric probe for one source")
        probes.add(item)
    sources = sorted({source for _, source in probes})
    if len(sources) > SOURCE_CAP:
        raise ValueError("at most 12 declared sources supported")
    bits = {name: 1 << i for i, name in enumerate(sources)}
    size = 1 << len(sources)
    lost = [0] * size
    coverage = {}
    for point in points:
        mask = 0
        for probe, source in probes:
            if abs(point - probe) <= radius:
                mask |= bits[source]
        lost[mask] += 1
        coverage[point] = mask
    nominal = lost[0]
    lost[0] = 0
    for bit in bits.values():
        for mask in range(size):
            if mask & bit:
                lost[mask] += lost[mask ^ bit]
    counts = [mask.bit_count() for mask in range(size)]
    names = [tuple(s for s, bit in bits.items() if mask & bit) for mask in range(size)]
    best, best_outage = None, None
    no_protection_worst = None
    # Three possible statuses for any source: protected, failed, or neither.
    # Across all protections this enumerates at most 3**12 pairs.
    for protected in range(size):
        if counts[protected] > max_protected:
            continue
        available = (size - 1) ^ protected
        failed, worst = available, None
        while True:
            if counts[failed] <= max_losses:
                item = (-lost[failed], counts[failed], names[failed], failed)
                if worst is None or item < worst:
                    worst = item
            if not failed:
                break
            failed = (failed - 1) & available
        worst_loss = -worst[0]
        if not protected:
            no_protection_worst = worst_loss
        option = (worst_loss, counts[protected], names[protected])
        if best is None or option < best:
            best, best_outage = option, worst[3]
    nominal_covered = len(points) - nominal
    return {
        "scope": "PINNED_OFFSETS_MINIMAX_ASSUMED_IMMUNITY_NOT_PROBABILITY",
        "critical_offsets_sha256": critical_pin,
        "probe_sources_sha256": probes_pin,
        "radius_exact": str(radius),
        "max_protected_sources": max_protected,
        "max_lost_unprotected_sources": max_losses,
        "critical_offset_count": len(points),
        "nominal_covered_count": nominal_covered,
        "nominal_gap_offsets_exact": [str(p) for p, mask in coverage.items() if not mask],
        "unprotected_worst_case_retained_count": nominal_covered - no_protection_worst,
        "optimal_worst_case_retained_count": nominal_covered - best[0],
        "guaranteed_retained_count_gain_over_no_protection": no_protection_worst - best[0],
        "protected_source_witness": list(best[2]),
        "worst_case_lost_sources_witness": list(names[best_outage]),
        "worst_case_newly_lost_offsets_exact": [
            str(p) for p, mask in coverage.items() if mask and mask & best_outage == mask
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("critical-offsets", "probes"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("critical-sha256", "probe-sha256", "radius"):
        parser.add_argument("--" + name, required=True)
    for name in ("max-protected", "max-losses"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(read_capped(args.critical_offsets), args.critical_sha256,
                       read_capped(args.probes), args.probe_sha256, args.radius,
                       args.max_protected, args.max_losses)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"protection tradeoff unavailable: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
