#!/usr/bin/env python3
"""Audit whether a specifically declared certificate covers a frozen capture.

Certificate validity is [valid_from_utc, valid_until_utc); the capture interval
is closed. Range and aperture bounds are closed. Values and declared absolute
uncertainty bounds use the quantity's SI unit; apertures are seconds. A single
scope must cover the full capture, and overlapping scopes are not cherry-picked.
This checks the supplied declarations, not the certificate issuer, the timing
source, physical traceability, or actual instrument performance.
"""
import argparse
from datetime import date
from fractions import Fraction
import json
from pathlib import Path
import re

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, fields, items, match, pinned, query_number

UTC = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?Z")
MAX_SCOPE_CHECKS = 100_000


def utc(value):
    m = UTC.fullmatch(value) if type(value) is str else None
    if m is None:
        raise ValueError("expected explicit UTC timestamp with Z and at most nine fractional digits")
    y, month, d, h, minute, second = map(int, m.groups()[:6])
    if h > 23 or minute > 59 or second > 59:
        raise ValueError("invalid UTC clock or unsupported leap second")
    n = date(y, month, d).toordinal() * 86400 + h * 3600 + minute * 60 + second
    tail = m[7]
    return Fraction(n) + (Fraction(int(tail), 10**len(tail)) if tail else 0)


def identity(v):
    if not match(v, IDENT):
        raise ValueError("invalid frozen identifier")
    return v


def index(rows, key, schema, limit):
    ans = {}
    for row in items(rows, 1, limit):
        fields(row, schema)
        ident = identity(row[key])
        if ident in ans:
            raise ValueError(f"duplicate {key}")
        ans[ident] = row
    return ans


def interval(value, *, nonnegative=False):
    lo, hi = map(query_number, items(value, 2, 2))
    if lo > hi or (nonnegative and lo < 0):
        raise ValueError("invalid interval")
    return lo, hi


def contained(child, outer):
    return outer[0] <= child[0] <= child[1] <= outer[1]


def scope(row):
    channel, mode = identity(row["channel"]), identity(row["mode"])
    quantity = row["quantity"]
    if quantity not in ("voltage_V", "current_A"):
        raise ValueError("quantity must explicitly specify V or A")
    return channel, mode, quantity, interval(row["range_si"]), interval(row["aperture_s"], nonnegative=True)


def audit(registry, roster):
    fields(registry, {"certificates"})
    fields(roster, {"captures"})
    certs = index(registry["certificates"], "certificate_id",
                  {"certificate_id", "equipment_id", "valid_from_utc", "valid_until_utc", "scopes"}, 512)
    captures = index(roster["captures"], "capture_id",
                     {"capture_id", "certificate_id", "equipment_id", "channel", "mode", "quantity",
                      "range_si", "aperture_s", "start_utc", "end_utc", "max_uncertainty_si"}, 2048)
    parsed = {}
    for k, cert in certs.items():
        start, end = utc(cert["valid_from_utc"]), utc(cert["valid_until_utc"])
        if end <= start:
            raise ValueError("certificate validity must have positive duration")
        scopes = index(cert["scopes"], "scope_id",
                       {"scope_id", "channel", "mode", "quantity", "range_si", "aperture_s", "uncertainty_si"}, 128)
        details = {}
        for p, r in scopes.items():
            u = None if r["uncertainty_si"] is None else query_number(r["uncertainty_si"])
            if u is not None and u < 0:
                raise ValueError("uncertainty bound cannot be negative")
            details[p] = scope(r), u
        parsed[k] = identity(cert["equipment_id"]), start, end, details
    report, work = [], 0
    for key in sorted(captures):
        r = captures[key]
        wanted = scope(r)
        k, device = identity(r["certificate_id"]), identity(r["equipment_id"])
        a, b = utc(r["start_utc"]), utc(r["end_utc"])
        u = query_number(r["max_uncertainty_si"])
        if a > b or u < 0:
            raise ValueError("invalid capture time or uncertainty requirement")
        details = None
        matches, passing = [], None
        if k not in parsed:
            status = "HOLD_MISSING_CERTIFICATE"
        else:
            equip, t0, t1, details = parsed[k]
            if device != equip:
                status = "HOLD_EQUIPMENT_MISMATCH"
            elif not t0 <= a <= b < t1:
                status = "HOLD_OUTSIDE_VALIDITY"
            else:
                work += len(details)
                if work > MAX_SCOPE_CHECKS:
                    raise ValueError("scope comparison budget exceeded")
                c, m, q, rg, ap = wanted
                matches = sorted(s for s, ((sc, sm, sq, srg, sap), _) in details.items()
                                 if (c, m, q) == (sc, sm, sq) and contained(rg, srg) and contained(ap, sap))
                if not matches:
                    status = "HOLD_OUT_OF_SCOPE"
                elif len(matches) > 1:
                    status = "HOLD_AMBIGUOUS_SCOPE"
                else:
                    passing = details[matches[0]][1]
                    status = ("HOLD_UNCERTAINTY_NOT_DECLARED" if passing is None else
                              "HOLD_UNCERTAINTY_TOO_LARGE" if passing > u else "APPLICABLE")
        report.append({"capture_id": key, "certificate_id": k, "status": status,
                       "matching_scope_ids": matches,
                       "declared_uncertainty_si": None if passing is None else str(passing)})
    count = sum(x["status"] == "APPLICABLE" for x in report)
    return {"scope": "DECLARED_CALIBRATION_CERTIFICATE_COVERAGE_NOT_PHYSICAL_TRACEABILITY",
            "status": "APPLICABLE" if count == len(report) else "HOLD",
            "captures": report, "applicable": count, "planned": len(report)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("registry", "roster"):
        p.add_argument(n, type=Path)
        p.add_argument(f"--expected-{n}-sha256", required=True)
    a = p.parse_args()
    try:
        report = audit(pinned(a.registry, a.expected_registry_sha256),
                       pinned(a.roster, a.expected_roster_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"certificate applicability audit unavailable: {exc}\n")
    report.update(registry_sha256=a.expected_registry_sha256, roster_sha256=a.expected_roster_sha256)
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return int(report["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
