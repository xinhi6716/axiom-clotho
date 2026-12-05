#!/usr/bin/env python3
"""Plan minimum source protection for an exact pinned critical-offset roster.

Protected sources are assumed immune to the declared coherent outage. Protection
does not add probes, change coverage or validate that immunity is attainable.
An optional independently pinned source eligibility CSV restricts which declared
sources can be selected for protection. All sources still cover their probe
offsets and all unprotected sources still contribute to the outage budget.
"""
import argparse
import csv
from itertools import combinations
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


def audit(critical_raw, critical_pin, probes_raw, probes_pin, radius, losses, *,
          eligibility_raw=None, eligibility_pin=None):
    """Minimize protected source count, breaking ties by sorted source ID tuple."""
    radius = offset(radius)
    if radius < 0 or type(losses) is not int or not 0 <= losses <= SOURCE_CAP:
        raise ValueError("require nonnegative radius and integer loss budget at most 12")
    points = sorted(offset(x) for x, in pinned_rows(
        critical_raw, critical_pin, ["critical_offset"], CRITICAL_CAP))
    if len(set(points)) != len(points):
        raise ValueError("duplicate numeric critical offset")
    probes = set()
    for x, source in pinned_rows(probes_raw, probes_pin, ["probe_offset", "source_id"], PROBE_CAP):
        row = offset(x), source
        if not SOURCE.fullmatch(source) or row in probes:
            raise ValueError("invalid source ID or duplicate numeric probe for one source")
        probes.add(row)
    sources = sorted({source for _, source in probes})
    if len(sources) > SOURCE_CAP:
        raise ValueError("at most 12 distinct declared sources supported")
    eligible = sources
    if (eligibility_raw is None) != (eligibility_pin is None):
        raise ValueError("provide both eligibility roster and independently pinned SHA-256")
    if eligibility_raw is not None:
        rows = {}
        for source, allowed in pinned_rows(
                eligibility_raw, eligibility_pin, ["source_id", "protection_eligible"], SOURCE_CAP):
            if source not in sources or source in rows or allowed not in {"0", "1"}:
                raise ValueError("invalid, unknown, or duplicate source eligibility row")
            rows[source] = allowed == "1"
        if rows.keys() != set(sources):
            raise ValueError("source eligibility roster must cover every declared probe source")
        eligible = [source for source in sources if rows[source]]
    bits = {source: 1 << i for i, source in enumerate(sources)}
    eligible_mask = sum(bits[source] for source in eligible)
    gaps = []
    vulnerable = []
    unprotectable = []
    cover = set()
    for x in points:
        mask = 0
        for p, source in probes:
            if abs(x - p) <= radius:
                mask |= bits[source]
        if not mask:
            gaps.append(str(x))
        elif mask.bit_count() <= losses:
            cover.add(mask)
            vulnerable.append(str(x))
            if not (mask & eligible_mask):
                unprotectable.append(str(x))

    witness = None
    if not gaps and not unprotectable:
        # A declared offset can be lost iff its nonempty source set is
        # unprotected and fits the outage budget. One protected source in that
        # set prevents loss for every coherent outage. Larger source sets are
        # already robust, irrespective of the witness.
        for size in range(len(eligible) + 1):
            for choice in combinations(eligible, size):
                protected = sum(bits[source] for source in choice)
                if all(mask & protected for mask in cover):
                    witness = list(choice)
                    break
            if witness is not None:
                break

    result = {
        "scope": "PINNED_OFFSETS_ASSUME_PROTECTED_SOURCES_IMMUNE_NOT_FAILURE_PROBABILITY",
        "critical_offsets_sha256": critical_pin,
        "probe_sources_sha256": probes_pin,
        "radius_exact": str(radius),
        "max_lost_unprotected_sources": losses,
        "critical_offset_count": len(points),
        "nominal_gap_offsets_exact": gaps,
        "initially_vulnerable_offsets_exact": vulnerable,
        "initially_robust_offset_count": len(points) - len(gaps) - len(vulnerable),
        "protection_possible": witness is not None,
        "minimum_protected_source_count": len(witness) if witness is not None else None,
        "protected_source_witness": witness,
    }
    if eligibility_raw is not None:
        result.update(
            protection_eligibility_sha256=eligibility_pin,
            protection_eligible_source_count=len(eligible),
            unprotectable_vulnerable_offsets_exact=unprotectable,
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical-offsets", type=Path, required=True)
    parser.add_argument("--critical-sha256", required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--radius", required=True)
    parser.add_argument("--losses", type=int, required=True)
    parser.add_argument("--protection-eligibility", type=Path,
                        help="pinned CSV: source_id,protection_eligible (literal 0 or 1)")
    parser.add_argument("--protection-eligibility-sha256")
    args = parser.parse_args(argv)
    if (args.protection_eligibility is None) != (args.protection_eligibility_sha256 is None):
        parser.error("provide both protection eligibility and its SHA-256")
    try:
        result = audit(read_capped(args.critical_offsets), args.critical_sha256,
                       read_capped(args.probes), args.probe_sha256, args.radius, args.losses,
                       eligibility_raw=(read_capped(args.protection_eligibility)
                                        if args.protection_eligibility is not None else None),
                       eligibility_pin=args.protection_eligibility_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"protected-source audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
