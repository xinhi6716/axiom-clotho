#!/usr/bin/env python3
"""Find offsets necessarily lost in any budget-feasible outage that loses each anchor.

Anchor, critical and probe rosters are independently SHA-256 pinned. One
coherent set of failed sources applies to all offsets. Not a failure probability.
"""
import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE_CAP, SOURCE, offset, pinned_rows, read_capped,
    )
else:
    from audit_calibration_critical_offsets import (
        CRITICAL_CAP, PROBE_CAP, SOURCE_CAP, SOURCE, offset, pinned_rows, read_capped,
    )

ANCHOR_CAP = 64


def _offsets(raw, digest, field, cap):
    values = sorted(offset(cell) for cell, in pinned_rows(raw, digest, [field], cap))
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate numeric {field}")
    return values


def audit(critical_raw, critical_pin, probe_raw, probe_pin, anchor_raw, anchor_pin,
          radius, max_losses):
    """Return each feasible anchor's minimal outage and intersection of losses."""
    radius = offset(radius)
    if radius < 0 or type(max_losses) is not int or not 0 <= max_losses <= SOURCE_CAP:
        raise ValueError("radius and integer outage budget must be nonnegative and bounded")
    critical = _offsets(critical_raw, critical_pin, "critical_offset", CRITICAL_CAP)
    anchors = _offsets(anchor_raw, anchor_pin, "anchor_offset", ANCHOR_CAP)
    if not set(anchors).issubset(critical):
        raise ValueError("anchor offsets must belong to the pinned critical roster")
    probes = set()
    for point, source in pinned_rows(
            probe_raw, probe_pin, ["probe_offset", "source_id"], PROBE_CAP):
        key = (offset(point), source)
        if not SOURCE.fullmatch(source) or key in probes:
            raise ValueError("invalid source or duplicate numeric probe for one source")
        probes.add(key)
    sources = sorted({source for _, source in probes})
    if len(sources) > SOURCE_CAP:
        raise ValueError("at most 12 sources supported")

    bits = {source: 1 << i for i, source in enumerate(sources)}
    cover = {}
    for x in critical:
        mask = 0
        for probe, source in probes:
            if abs(x - probe) <= radius:
                mask |= bits[source]
        cover[x] = mask

    rows = []
    for anchor in anchors:
        needed = cover[anchor]
        named = [source for source, bit in bits.items() if needed & bit]
        feasible = bool(needed) and len(named) <= max_losses
        status = "FEASIBLE" if feasible else ("NOMINAL_GAP" if not needed else "OVER_BUDGET")
        # Every inducing outage contains needed, and needed itself is feasible.
        # Therefore the intersection equals the loss set attained by needed alone.
        forced = [str(point) for point, mask in cover.items()
                  if mask and not (mask & ~needed)] if feasible else None
        rows.append({
            "anchor_offset_exact": str(anchor),
            "status": status,
            "minimal_sources_to_lose": named if needed else None,
            "forced_newly_lost_offsets_exact": forced,
        })
    return {
        "scope": "PINNED_CRITICAL_OFFSETS_UNAVOIDABLE_COLOSS_NOT_PROBABILITY",
        "critical_offsets_sha256": critical_pin,
        "probe_sources_sha256": probe_pin,
        "anchor_offsets_sha256": anchor_pin,
        "radius_exact": str(radius),
        "max_lost_sources": max_losses,
        "nominal_gap_offsets_exact": [str(point) for point, mask in cover.items() if not mask],
        "anchors": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("critical-offsets", "probes", "anchor-offsets"):
        parser.add_argument(f"--{role}", type=Path, required=True)
        parser.add_argument(f"--{role}-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--max-lost-sources", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_capped(args.critical_offsets), args.critical_offsets_sha256,
                       read_capped(args.probes), args.probes_sha256,
                       read_capped(args.anchor_offsets), args.anchor_offsets_sha256,
                       args.radius, args.max_lost_sources)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"forced co-loss audit unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
