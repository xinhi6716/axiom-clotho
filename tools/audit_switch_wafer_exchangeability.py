#!/usr/bin/env python3
"""Preflight physical units for marginal coverage of one new wafer or lot.

The declared sampling unit cannot be silently enlarged by counting multiple
wafers from one calibration lot as independent. The lot alternative ranks
maxima over complete, comparable lot rosters, not a subset of wafers selected
after observing outcomes. The preflight rejects design drift conservatively:
different declared sizes/protocols need a separately justified design. These
metadata checks do not establish exchangeability, authenticate lineage, or
justify simultaneous coverage across multiple future wafers or lots.
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields


ROLES = ("TRAIN", "CALIBRATION", "PROSPECTIVE")
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
RATIONAL = re.compile(r"(?:[0-9]{1,30}(?:/[0-9]{1,30}|\.[0-9]{1,30})?)\Z")
MAX_BYTES = 4_000_000
LIMITATION = "DECLARED_SINGLE_NEW_UNIT_DESIGN_ONLY_EXCHANGEABILITY_NOT_ESTABLISHED"


def _match(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _fields(obj, fields, kind):
    if type(obj) is not dict or obj.keys() != fields:
        raise ValueError(f"unexpected {kind} fields")


def _integer(value, minimum):
    return type(value) is int and minimum <= value <= 10**18


def _protocols(rows):
    if type(rows) is not list or not rows:
        raise ValueError("expected a nonempty protocol catalog")
    out = {}
    for p in rows:
        _fields(p, {"protocol_id", "thermal_mk", "aperture_ns", "protocol_sha256",
                    "planned_cells_per_wafer"}, "protocol")
        name, digest = p["protocol_id"], p["protocol_sha256"]
        aperture = p["aperture_ns"]
        if (not _match(ID, name) or name in out or not _match(SHA, digest)
                or not _integer(p["thermal_mk"], 1)
                or not _integer(p["planned_cells_per_wafer"], 1)
                or type(aperture) is not list or len(aperture) != 2
                or not all(_integer(t, 0) for t in aperture) or aperture[0] > aperture[1]):
            raise ValueError("invalid protocol fingerprint, temperature, aperture or roster size")
        # Digest may identify the same base recipe across design variations.
        signature = (digest, p["thermal_mk"], tuple(aperture), p["planned_cells_per_wafer"])
        out[name] = signature
    return out


def _rank(alpha, n, checks):
    target = (n + 1) * (1 - alpha)
    k = -(-target.numerator // target.denominator)
    return {"n": n, "k": k, "minimum_alpha_for_finite_rank": str(Fraction(1, n + 1)),
            "finite_rank_arithmetically_available": k <= n,
            "candidate_under_declared_checks": checks and k <= n}


def audit(payload):
    """Inspect a declaration without outcomes; CLI additionally verifies a pinned SHA."""
    _fields(payload, {"alpha", "protocols", "wafers"}, "manifest")
    a = payload["alpha"]
    if not _match(RATIONAL, a):
        raise ValueError("alpha must be an exact rational string")
    try:
        alpha = Fraction(a)
    except ZeroDivisionError as e:
        raise ValueError("invalid alpha denominator") from e
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    protocols = _protocols(payload["protocols"])
    wafers = payload["wafers"]
    if type(wafers) is not list or not wafers:
        raise ValueError("expected a nonempty wafer roster")
    seen = set()
    counts = {r: Counter() for r in ROLES}
    signatures = defaultdict(Counter)
    for w in wafers:
        _fields(w, {"role", "wafer_id", "lot_id", "protocol_id", "planned_cell_ids"}, "wafer")
        role, wid, lot, pid, cells = (w[k] for k in ("role", "wafer_id", "lot_id",
                                                     "protocol_id", "planned_cell_ids"))
        if (role not in ROLES or not _match(ID, wid) or wid in seen or not _match(ID, lot)
                or not _match(ID, pid) or pid not in protocols):
            raise ValueError("wafer has invalid identity, role, lot, protocol, or duplicate assignment")
        signature = protocols[pid]
        if (type(cells) is not list or len(cells) != signature[-1]
                or not all(_match(ID, x) for x in cells) or len(set(cells)) != len(cells)):
            raise ValueError("planned cell roster differs from the frozen protocol or contains duplicates")
        seen.add(wid)
        counts[role][lot] += 1
        if role != "TRAIN":
            signatures[(role, lot)][signature] += 1
    if not all(counts.values()):
        raise ValueError("TRAIN, CALIBRATION and PROSPECTIVE must all have declared wafers")
    lot_roles = defaultdict(list)
    for role in ROLES:
        for lot in counts[role]:
            lot_roles[lot].append(role)
    cross = {lot: roles for lot, roles in sorted(lot_roles.items()) if len(roles) > 1}
    repeated = {r: {lot: n for lot, n in sorted(counts[r].items()) if n > 1}
                for r in ("CALIBRATION", "PROSPECTIVE")}
    wafer_regimes = {signature for profile in signatures.values() for signature in profile}
    lot_regimes = {tuple(sorted(profile.items())) for profile in signatures.values()}
    shared_block = ["PHYSICAL_LOT_CROSSES_ROLES"] if cross else []
    wafer_block = shared_block + (["CALIBRATION_WAFERS_SHARE_PHYSICAL_LOT"]
                                 if repeated["CALIBRATION"] else [])
    lot_block = list(shared_block)
    if len(wafer_regimes) != 1:
        wafer_block.append("MULTIPLE_WAFER_PROTOCOL_OR_ROSTER_REGIMES")
    if len(lot_regimes) != 1:
        lot_block.append("MULTIPLE_LOT_PROTOCOL_OR_ROSTER_REGIMES")
    wafer_rank = _rank(alpha, sum(counts["CALIBRATION"].values()), not wafer_block)
    lot_rank = _rank(alpha, len(counts["CALIBRATION"]), not lot_block)
    return {
        "scope": LIMITATION,
        "status": "WAFER_DESIGN_BLOCKED" if wafer_block else "PREFLIGHT_OK",
        "alpha": str(alpha),
        "counts": {r: {"wafers": sum(counts[r].values()), "lots": len(counts[r])} for r in ROLES},
        "cross_role_lots": cross,
        "multi_wafer_lots": repeated,
        "wafer_protocol_regimes": len(wafer_regimes),
        "lot_protocol_roster_regimes": len(lot_regimes),
        "wafer": {**wafer_rank, "design_blockers": wafer_block},
        "lot_maximum": {**lot_rank, "design_blockers": lot_block},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--expected-manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with open(args.manifest, "rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_manifest_sha256:
            raise ValueError("manifest size or pinned SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"switch wafer design preflight unavailable: {exc}\n")
    print(json.dumps({**result, "manifest_sha256": args.expected_manifest_sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
