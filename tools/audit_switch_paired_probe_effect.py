#!/usr/bin/env python3
"""Audit a paired early-probe control on one prespecified final binary endpoint.

The full planned pair roster is assessed, including explicit unknowns.
Bounds are attainable under arbitrary binary completions and do not assume
missing at random. A one-sided Fisher sharp-null test (early probe increases
switching) is available only for complete, order-adherent observations and
an externally validated design with independent fair assignments within
pairs and no interference. An input declaration does not prove that design,
the clock, or a physical mechanism; the effect pertains to the probe protocol.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

MAX_BYTES = 1_000_000
MAX_PAIRS = 2048
IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
RANDOMIZED = "DECLARED_PAIRED_FAIR_INDEPENDENT"
DESCRIPTIVE = "MATCHED_DESCRIPTIVE"


def _read(raw, expected_sha256, name, fields):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError(f"{name}: expected bounded receipt bytes")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{name}: receipt SHA-256 mismatch")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(obj) is not dict or obj.keys() != fields:
        raise ValueError(f"{name}: unexpected fields")
    return obj


def _id(name):
    if type(name) is not str or IDENTIFIER.fullmatch(name) is None:
        raise ValueError("invalid pair or unit identifier")
    return name


def _order(values, early, control):
    if type(values) is not list or len(values) != 2 or set(map(_id, values)) != {early, control}:
        raise ValueError("acquisition order must list the exact two physical units")
    return values == [early, control]


def _binary(value):
    if value is None:
        return (0, 1)
    if type(value) is not int or value not in (0, 1):
        raise ValueError("outcome must be binary integer or explicitly null")
    return (value, value)


def _tail(discordant, observed_positive):
    coefficient, tail = 1, 0
    for k in range(discordant+1):
        if k >= observed_positive:
            tail += coefficient
        coefficient = coefficient * (discordant-k) // (k+1)
    return Fraction(tail, 1 << discordant)


def audit(design_raw, outcomes_raw, *, expected_design_sha256, expected_outcomes_sha256):
    design = _read(design_raw, expected_design_sha256, "design",
                   {"assignment", "final_elapsed_s", "pairs"})
    outcomes = _read(outcomes_raw, expected_outcomes_sha256, "outcomes",
                     {"final_elapsed_s", "pairs"})
    assignment = design["assignment"]
    if assignment not in (RANDOMIZED, DESCRIPTIVE):
        raise ValueError("unsupported assignment declaration")
    final = number(design["final_elapsed_s"])
    if final <= 0 or number(outcomes["final_elapsed_s"]) != final:
        raise ValueError("endpoint must be a matching positive final elapsed time")
    pairs, endpoints = design["pairs"], outcomes["pairs"]
    if (type(pairs) is not dict or not 1 <= len(pairs) <= MAX_PAIRS or
            type(endpoints) is not dict or endpoints.keys() != pairs.keys()):
        raise ValueError("outcomes must retain the exact bounded planned pair roster")

    used = set()
    missing = deviations = early_only = control_only = 0
    lower = upper = 0
    orders = {"EARLY_FIRST": 0, "CONTROL_FIRST": 0}
    for pair_id, row in sorted(pairs.items()):
        _id(pair_id)
        if type(row) is not dict or row.keys() != {"early_unit", "control_unit", "planned_acquisition_order"}:
            raise ValueError("invalid planned pair fields")
        e, c = _id(row["early_unit"]), _id(row["control_unit"])
        if e == c or e in used or c in used:
            raise ValueError("one physical unit cannot recur across or within pairs")
        used.update((e, c))
        intended_order = _order(row["planned_acquisition_order"], e, c)
        record = endpoints[pair_id]
        if type(record) is not dict or record.keys() != {"early", "control", "observed_acquisition_order"}:
            raise ValueError("invalid observed pair fields")
        observed_order = _order(record["observed_acquisition_order"], e, c)
        deviations += intended_order != observed_order
        orders["EARLY_FIRST" if observed_order else "CONTROL_FIRST"] += 1
        ea, eb = _binary(record["early"])
        ca, cb = _binary(record["control"])
        lower += ea-cb
        upper += eb-ca
        if ea != eb or ca != cb:
            missing += 1
        else:
            early_only += ea > ca
            control_only += ca > ea
    n = len(pairs)
    p = None
    if assignment == DESCRIPTIVE:
        inference = "NOT_RANDOMIZED"
    elif missing or deviations:
        inference = "HOLD_MISSING_OR_ORDER_DEVIATION"
    else:
        inference = "DECLARED_FAIR_PAIRED_SHARP_NULL"
        p = str(_tail(early_only+control_only, early_only))
    return {
        "scope": "PAIRED_BINARY_PROBE_PROTOCOL_NOT_PHYSICAL_MECHANISM",
        "design_sha256": expected_design_sha256, "outcomes_sha256": expected_outcomes_sha256,
        "assignment": assignment, "final_elapsed_s": str(final),
        "planned_pairs": n, "pairs_with_unknown_endpoint": missing,
        "order_protocol_deviations": deviations, "observed_order_counts": orders,
        "complete_discordant_early_only": early_only,
        "complete_discordant_control_only": control_only,
        "observed_whole_roster_risk_difference": str(Fraction(lower,n)) if not missing else None,
        "whole_roster_early_minus_control_risk_difference_bounds": [
            str(Fraction(lower,n)), str(Fraction(upper,n))],
        "inference_status": inference, "sharp_null_increase_upper_tail_p": p,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("design", "outcomes"):
        parser.add_argument(key, type=Path)
        parser.add_argument(f"--expected-{key}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        blobs = []
        for path in (args.design, args.outcomes):
            with path.open("rb") as handle:
                blobs.append(handle.read(MAX_BYTES+1))
        result = audit(*blobs, expected_design_sha256=args.expected_design_sha256,
                       expected_outcomes_sha256=args.expected_outcomes_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"paired probe assessment unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["inference_status"].startswith("HOLD_"))


if __name__ == "__main__":
    raise SystemExit(main())
