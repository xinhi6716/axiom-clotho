#!/usr/bin/env python3
"""Protect the priority-weighted retained mass of externally pinned critical offsets.

Weights are positive integer design priorities, not probabilities. Protection
assumes immunity; no probe placement, nominal-gap repair, or equipment claim.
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

WEIGHT = re.compile(r"[1-9][0-9]{0,8}")


def audit(critical_raw, critical_pin, probes_raw, probes_pin, radius,
          max_protected, max_losses):
    radius = offset(radius)
    if radius < 0 or any(type(k) is not int or not 0 <= k <= SOURCE_CAP
                         for k in (max_protected, max_losses)):
        raise ValueError("require nonnegative radius and bounded integer budgets")
    critical = {}
    for x, w in pinned_rows(critical_raw, critical_pin,
                            ["critical_offset", "priority_weight"], CRITICAL_CAP):
        point = offset(x)
        if point in critical or not WEIGHT.fullmatch(w):
            raise ValueError("duplicate numeric offset or invalid positive priority weight")
        critical[point] = int(w)
    probes = set()
    for x, source in pinned_rows(probes_raw, probes_pin, ["probe_offset", "source_id"], PROBE_CAP):
        key = (offset(x), source)
        if not SOURCE.fullmatch(source) or key in probes:
            raise ValueError("invalid source or duplicate numeric probe for same source")
        probes.add(key)
    sources = sorted({source for _, source in probes})
    if len(sources) > SOURCE_CAP:
        raise ValueError("at most 12 sources supported")
    bits = {source: 1 << i for i, source in enumerate(sources)}
    n = 1 << len(sources)
    loss = [0] * n
    cover = {}
    for point, weight in sorted(critical.items()):
        mask = 0
        for probe, source in probes:
            if abs(probe - point) <= radius:
                mask |= bits[source]
        cover[point] = mask
        loss[mask] += weight
    nominal_gap = loss[0]
    loss[0] = 0
    for bit in bits.values():
        for mask in range(n):
            if mask & bit:
                loss[mask] += loss[mask ^ bit]
    names = [tuple(source for source, bit in bits.items() if mask & bit) for mask in range(n)]
    counts = [len(row) for row in names]
    # After processing a bit, each cell may choose either presence value for
    # that bit in its witness, while unprocessed bits still match the cell.
    # Initialization enforces the outage budget before any maximization.
    worst = [(-loss[m], counts[m], names[m], m) if counts[m] <= max_losses else None
             for m in range(n)]
    for bit in bits.values():
        for mask in range(n):
            if mask & bit:
                alternative = worst[mask ^ bit]
                if alternative is not None and (worst[mask] is None or alternative < worst[mask]):
                    worst[mask] = alternative
    full = n - 1
    protected = min((m for m in range(n) if counts[m] <= max_protected),
                    key=lambda m: (-worst[full ^ m][0], counts[m], names[m]))
    failed = worst[full ^ protected][3]
    nominal_covered = sum(critical.values()) - nominal_gap

    def points(mask_test):
        return [{"offset_exact": str(p), "priority_weight": critical[p]}
                for p, mask in cover.items() if mask_test(mask)]

    return {
        "scope": "PINNED_PRIORITY_WEIGHTS_ASSUMED_IMMUNITY_NOT_PROBABILITY",
        "weighted_critical_offsets_sha256": critical_pin,
        "probe_sources_sha256": probes_pin,
        "radius_exact": str(radius),
        "max_protected_sources": max_protected,
        "max_lost_unprotected_sources": max_losses,
        "nominal_covered_weight": nominal_covered,
        "nominal_gap_weight": nominal_gap,
        "nominal_gap_offsets": points(lambda m: not m),
        "unprotected_worst_case_retained_weight": nominal_covered + worst[full][0],
        "optimal_worst_case_retained_weight": nominal_covered - loss[failed],
        "guaranteed_weight_gain_over_no_protection": -worst[full][0] - loss[failed],
        "protected_sources_witness": list(names[protected]),
        "worst_case_lost_sources_witness": list(names[failed]),
        "worst_case_newly_lost_offsets": points(lambda m: m and m & failed == m),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weighted-critical-offsets", "probes"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("weighted-critical-sha256", "probe-sha256", "radius"):
        parser.add_argument("--" + name, required=True)
    for name in ("max-protected", "max-losses"):
        parser.add_argument("--" + name, type=int, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(read_capped(args.weighted_critical_offsets), args.weighted_critical_sha256,
                       read_capped(args.probes), args.probe_sha256, args.radius,
                       args.max_protected, args.max_losses)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"weighted protection audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
