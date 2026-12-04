#!/usr/bin/env python3
"""Fit finite-grid switch distributions at named, numerical training anchors.

Process coordinates and their common unit are declared, not inferred or
converted. Fit uses the pre-existing train-only equal-chip stratified interval
likelihood. A declared sparse or unobserved anchor stays in the artifact with
null PMF: it must not be skipped when choosing an interpolation bracket.
Neither this fit nor a later interpolation certifies process monotonicity,
causal effects, wafer identity, or transfer to unseen material regimes.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import fit_switch_stratified_baseline as strat
else:
    import fit_switch_stratified_baseline as strat


TRAIN_FIELDS = {"split", "horizons", "observations", "max_iterations",
                "tolerance", "min_distinct_wafers", "shrinkage_to_pooled",
                "fallback"}
ANCHOR_FIELDS = {"process_unit", "anchor_coordinates", "max_anchor_gap"}
MAX_COORDINATE_CHARS = 46
UNIT = re.compile(r"[A-Za-z0-9_./:-]{1,32}\Z")


def _coordinate(value):
    n = strat.em.number(value)
    if len(str(n)) > MAX_COORDINATE_CHARS:
        raise ValueError("canonical exact value exceeds artifact precision budget")
    return n


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= strat.em.MAX_BYTES:
        raise ValueError("expected bounded training receipt bytes")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("training receipt SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=strat.em.unique_fields)
    if type(doc) is not dict or set(doc) != TRAIN_FIELDS | ANCHOR_FIELDS:
        raise ValueError("expected a train-only receipt and declared numerical anchor policy")

    unit = doc["process_unit"]
    if type(unit) is not str or UNIT.fullmatch(unit) is None:
        raise ValueError("expected one shared declared process unit")
    by_name = doc["anchor_coordinates"]
    if type(by_name) is not dict or not 1 <= len(by_name) <= strat.MAX_STRATA:
        raise ValueError("expected bounded named anchor coordinates")
    coordinate = {strat._id(name): _coordinate(x) for name, x in by_name.items()}
    if len(set(coordinate.values())) != len(coordinate):
        raise ValueError("different anchor names resolve to the same exact numerical coordinate")
    gap = None if doc["max_anchor_gap"] is None else _coordinate(doc["max_anchor_gap"])
    if gap is not None and gap <= 0:
        raise ValueError("maximum anchor gap must be positive or null")
    observations = doc["observations"]
    if type(observations) is not dict:
        raise ValueError("training observations must be an object")
    for row in observations.values():
        if type(row) is not dict or type(row.get("stratum")) is not str or row["stratum"] not in coordinate:
            raise ValueError("every observed training stratum must have an exact declared anchor")

    if type(doc["horizons"]) is not list:
        raise ValueError("expected a declared horizon grid")
    # Consumers read canonical rational text; decimal input can otherwise
    # expand to a numerator/denominator wider than the common parser accepts.
    normalized = {k: doc[k] for k in TRAIN_FIELDS}
    normalized["horizons"] = [str(_coordinate(h)) for h in doc["horizons"]]
    receipt, pin = strat._sealed(normalized)
    fit = strat.audit(receipt, pin)
    source = fit["fit_artifact"]
    anchors = sorted(coordinate, key=coordinate.__getitem__)
    diag = []
    for name in anchors:
        d = fit["stratum_diagnostics"].get(name, {
            "status": "UNOBSERVED", "chip_count": 0, "distinct_wafer_count": 0,
        })
        diag.append({"name": name, "x": str(coordinate[name]), **d})

    artifact = None if source is None else {
        "horizons": source["horizons"], "process_unit": unit,
        "anchors": [{"process_value": str(coordinate[name]), "pmf": source["stratum_pmfs"].get(name)}
                    for name in anchors],
        "pooled_pmf": source["pooled_pmf"], "fallback": source["fallback"],
        "max_anchor_gap": None if gap is None else str(gap),
        "training_roster_canonical_sha256": source["training_roster_canonical_sha256"],
    }
    return {
        "scope": "TRAIN_ONLY_NUMERICAL_PROCESS_ANCHORS_FROZEN_UNIT_AND_GAP",
        "status": fit["status"], "fit_artifact": artifact,
        "training_receipt_sha256": expected_sha256,
        "pooled_numeric_status": fit["pooled_numeric_status"],
        "shrinkage_to_pooled": fit["shrinkage_to_pooled"],
        "min_distinct_wafers": fit["min_distinct_wafers"],
        "anchor_diagnostics": diag,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as h:
            result = audit(h.read(strat.em.MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        p.exit(2, f"process anchor fit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(result["status"] != "FITTED")


if __name__ == "__main__":
    raise SystemExit(main())
