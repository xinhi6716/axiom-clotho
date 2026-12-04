#!/usr/bin/env python3
"""Train a pooled and process-conditional first-switch baseline on sealed intervals.

Each declared wafer belongs to one stratum. Eligibility depends only on the
training wafer count. Shrinkage and sparse/unseen fallback are frozen in
the input receipt, never selected on evaluation rows. The interval fit uses
equal total weight per chip, not per wafer or per recorded cycle.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import fit_switch_interval_baseline as em
else:
    import fit_switch_interval_baseline as em

MAX_STRATA = 64
MAX_WORK = 25_000_000
FIT_ACCEPTED = "APPROX_OBJECTIVE_GAP_WITHIN_TOLERANCE"


def _sealed(doc):
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    return raw, sha256(raw).hexdigest()


def _id(value):
    if type(value) is not str or not em.ID.fullmatch(value):
        raise ValueError("expected a valid declared chip, wafer or stratum ID")
    return value


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= em.MAX_BYTES:
        raise ValueError("expected bounded training receipt bytes")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("training receipt SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=em.unique_fields)
    keys = {"split", "horizons", "observations", "max_iterations", "tolerance",
            "min_distinct_wafers", "shrinkage_to_pooled", "fallback"}
    if type(doc) is not dict or doc.keys() != keys or doc["split"] != "TRAIN_ONLY":
        raise ValueError("expected a sealed TRAIN_ONLY stratified fitting receipt")
    count, fallback = doc["min_distinct_wafers"], doc["fallback"]
    if type(count) is not int or not 1 <= count <= em.MAX_ROWS:
        raise ValueError("invalid training wafer threshold")
    if fallback not in ("POOL", "ABSTAIN"):
        raise ValueError("fallback must be POOL or ABSTAIN")
    shrink = em.number(doc["shrinkage_to_pooled"])
    if not 0 <= shrink <= 1 or shrink.denominator > 10**12:
        raise ValueError("require shrinkage in [0,1] and denominator at most 10^12")
    observations = doc["observations"]
    if type(observations) is not dict or not 1 <= len(observations) <= em.MAX_ROWS:
        raise ValueError("expected a bounded nonempty training chip roster")
    wafers = {}
    strata = defaultdict(dict)
    wafer_sets = defaultdict(set)
    pooled, train_roster = {}, {}
    for chip, row in observations.items():
        _id(chip)
        if type(row) is not dict or row.keys() != {"wafer_id", "stratum", "intervals"}:
            raise ValueError("expected wafer_id, stratum and intervals for each chip")
        wafer, stratum = _id(row["wafer_id"]), _id(row["stratum"])
        if wafers.setdefault(wafer, stratum) != stratum:
            raise ValueError("a declared physical wafer cannot span strata")
        train_roster[chip] = wafer
        wafer_sets[stratum].add(wafer)
        strata[stratum][chip] = pooled[chip] = row["intervals"]
        if len(strata) > MAX_STRATA:
            raise ValueError("too many process strata")
    cfg = {key: doc[key] for key in ("split", "horizons", "max_iterations", "tolerance")}

    def fit_receipt(rows):
        return _sealed({**cfg, "observations": rows})

    pool_receipt = fit_receipt(pooled)
    pool_ops = sum(b-a+1 for a,b,_ in em._receipt(*pool_receipt)[3])
    eligible = {s: fit_receipt(rows) for s, rows in sorted(strata.items())
                if len(wafer_sets[s]) >= count}
    group_ops = sum(sum(b-a+1 for a,b,_ in em._receipt(*r)[3]) for r in eligible.values())
    if (pool_ops+group_ops)*(doc["max_iterations"]+1) > MAX_WORK:
        raise ValueError("combined pooled and stratum fitting exceeds the work budget")
    pool = em.audit(*pool_receipt)
    strat_fits = {s: em.audit(*r) for s,r in eligible.items()} if pool["status"] == FIT_ACCEPTED else {}
    accepted = pool["status"] == FIT_ACCEPTED and all(f["status"] == FIT_ACCEPTED for f in strat_fits.values())
    artifact = None
    if accepted:
        p = pool["fit_artifact"]["portable_rational_pmf"]

        def mixed(local):
            q = local["fit_artifact"]["portable_rational_pmf"]
            return [str(shrink*Fraction(a)+(1-shrink)*Fraction(b)) for a,b in zip(p,q)]

        artifact = {"horizons": pool["fit_artifact"]["horizons"],
                    "training_roster_canonical_sha256": _sealed({"chips": train_roster})[1],
                    "pooled_pmf": p, "stratum_pmfs": {s: mixed(f) for s,f in strat_fits.items()},
                    "fallback": fallback}
    return {"scope": "TRAIN_ONLY_INTERVAL_EM_FROZEN_PROCESS_STRATA_AND_SHRINKAGE",
            "training_receipt_sha256": expected_sha256,
            "status": "FITTED" if accepted else "HOLD_NUMERIC_FIT_NOT_CERTIFIED_WITHIN_TOLERANCE",
            "fit_artifact": artifact, "pooled_numeric_status": pool["status"],
            "shrinkage_to_pooled": str(shrink), "min_distinct_wafers": count,
            "stratum_diagnostics": {
                s: {"distinct_wafer_count": len(wafer_sets[s]),
                    "chip_count": len(rows),
                    "status": (strat_fits[s]["status"] if s in strat_fits else
                               "SPARSE_FALLBACK" if s not in eligible else "NOT_FITTED")}
                for s,rows in sorted(strata.items())}}


def predict(artifact, stratum):
    """Return portable PMF on the frozen grid, or None for explicit abstention."""
    _id(stratum)
    if stratum in artifact["stratum_pmfs"]:
        return list(artifact["stratum_pmfs"][stratum])
    return list(artifact["pooled_pmf"]) if artifact["fallback"] == "POOL" else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as h:
            result = audit(h.read(em.MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        parser.exit(2, f"stratified switch fit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(result["status"] != "FITTED")


if __name__ == "__main__":
    raise SystemExit(main())
