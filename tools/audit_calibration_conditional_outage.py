#!/usr/bin/env python3
"""Audit all maximum-loss coherent outages conditional on observed source statuses.

Distinguish nominal gaps, already lost offsets, and offsets that could be
lost after additional failure. Scenario multiplicities are not probabilities.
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


def audit(critical_raw, critical_pin, probes_raw, probe_pin, radius, max_additional,
          known_failed=(), known_retained=()):
    radius = offset(radius)
    if radius < 0 or type(max_additional) is not int or not 0 <= max_additional <= SOURCE_CAP:
        raise ValueError("require nonnegative radius and bounded additional outage budget")
    critical = sorted(offset(x) for (x,) in pinned_rows(
        critical_raw, critical_pin, ["critical_offset"], CRITICAL_CAP))
    if len(set(critical)) != len(critical):
        raise ValueError("duplicate numeric critical offset")
    probes = [(offset(x), source) for x, source in pinned_rows(
        probes_raw, probe_pin, ["probe_offset", "source_id"], PROBE_CAP)]
    if len(set(probes)) != len(probes) or any(not SOURCE.fullmatch(s) for _, s in probes):
        raise ValueError("duplicate numeric probe or invalid source")
    sources = {source for _, source in probes}
    if len(sources) > SOURCE_CAP:
        raise ValueError("too many sources")

    def condition(values):
        if not isinstance(values, (list, tuple)) or any(
                not isinstance(s, str) or s not in sources for s in values):
            raise ValueError("conditions must name known roster sources")
        if len(values) != len(set(values)):
            raise ValueError("duplicate source condition")
        return set(values)

    failed, retained = condition(known_failed), condition(known_retained)
    if failed & retained:
        raise ValueError("one source cannot be both failed and retained")
    optional = sorted(sources - failed - retained)
    bits = {s: 1 << i for i, s in enumerate(optional)}
    n = 1 << len(bits)
    losses = [0] * n
    gaps, already, safe, residual = [], [], [], {}
    for point in critical:
        supporting = {s for x, s in probes if abs(point - x) <= radius}
        if not supporting:
            gaps.append(str(point))
        elif supporting <= failed:
            already.append(str(point))
        elif supporting & retained:
            safe.append(str(point))
        else:
            mask = sum(bits[s] for s in supporting - failed)
            residual[str(point)] = mask
            losses[mask] += 1

    # The additional loss of a scenario is the sum of all residual coverage
    # mask counts contained in its chosen additional failure mask.
    for bit in bits.values():
        for m in range(n):
            if m & bit:
                losses[m] += losses[m ^ bit]
    admissible = [m for m in range(n) if m.bit_count() <= max_additional]
    optimum = max(losses[m] for m in admissible)
    worst = [m for m in admissible if losses[m] == optimum]

    def names(m):
        return tuple(s for s, b in bits.items() if m & b)

    witness = min(worst, key=lambda m: (m.bit_count(), names(m)))
    # Superset transform of the maximum-loss indicators gives exact tie
    # incidence for each residual target, without rescanning all scenarios.
    incidence = [0] * n
    for m in worst:
        incidence[m] = 1
    for bit in bits.values():
        for m in range(n):
            if not m & bit:
                incidence[m] += incidence[m | bit]
    return {
        "scope": "CONDITIONAL_COHERENT_OUTAGE_MULTIPLICITIES_NOT_PROBABILITIES",
        "critical_offsets_sha256": critical_pin, "probe_sources_sha256": probe_pin,
        "radius_exact": str(radius), "max_additional_failed_sources": max_additional,
        "known_failed_sources": sorted(failed), "known_retained_sources": sorted(retained),
        "nominal_gap_offsets_exact": gaps, "already_lost_offsets_exact": already,
        "known_retained_offsets_exact": safe,
        "admissible_additional_outage_count": len(admissible),
        "maximum_additional_lost_count": optimum,
        "worst_outage_count": len(worst),
        "worst_additional_failed_sources_witness": names(witness),
        "worst_additional_lost_offsets_witness_exact": [
            point for point, m in residual.items() if m & witness == m],
        "residual_offset_worst_outage_incidence": [
            {"offset_exact": point, "worst_outages_losing_offset": incidence[m]}
            for point, m in residual.items()],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical-offsets", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    for name in ("critical-sha256", "probe-sha256", "radius"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-additional", required=True, type=int)
    parser.add_argument("--known-failed", action="append", default=[])
    parser.add_argument("--known-retained", action="append", default=[])
    opts = parser.parse_args(argv)
    try:
        result = audit(read_capped(opts.critical_offsets), opts.critical_sha256,
                       read_capped(opts.probes), opts.probe_sha256, opts.radius,
                       opts.max_additional, opts.known_failed, opts.known_retained)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"conditional outage audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
