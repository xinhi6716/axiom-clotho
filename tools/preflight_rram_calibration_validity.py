"""Check whether planned reads have in-scope, time-valid calibration metadata."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import re


UTC_SECOND = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


def instant(value):
    if not UTC_SECOND.fullmatch(value):
        raise ValueError
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")


def rows(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError
        for row in reader:
            if None in row or any(not value or value != value.strip() for value in row.values()):
                raise ValueError
            yield row


def audit(roster_path, evidence_path, cert_path):
    roster = {}
    for row in rows(roster_path, ["read_id", "instrument", "channel", "measurand"]):
        key = row.pop("read_id")
        if key in roster:
            raise ValueError
        roster[key] = tuple(row[field] for field in ("instrument", "channel", "measurand"))
    if not roster:
        raise ValueError

    certificates = {}
    for row in rows(cert_path, ["certificate", "instrument", "channel", "measurand", "from_utc", "until_utc"]):
        start, end = instant(row["from_utc"]), instant(row["until_utc"])
        scope = tuple(row[field] for field in ("instrument", "channel", "measurand"))
        key = (row["certificate"], scope)
        if key in certificates or start >= end:
            raise ValueError
        certificates[key] = start, end
    known_ids = {key for key, _ in certificates}

    evidence = {}
    for row in rows(evidence_path, ["read_id", "capture_utc", "certificate"]):
        key = row["read_id"]
        if key not in roster or key in evidence:
            raise ValueError
        evidence[key] = instant(row["capture_utc"]), row["certificate"]

    reasons = dict.fromkeys(("valid", "missing_read_metadata", "unknown_certificate",
                             "scope_mismatch", "before_validity", "expired"), 0)
    for key, scope in roster.items():
        if key not in evidence:
            status = "missing_read_metadata"
        else:
            capture, cert = evidence[key]
            if cert not in known_ids:
                status = "unknown_certificate"
            elif (cert, scope) not in certificates:
                status = "scope_mismatch"
            else:
                start, end = certificates[cert, scope]
                status = "before_validity" if capture < start else "expired" if capture >= end else "valid"
        reasons[status] += 1
    return {"planned_reads": len(roster), "reads_by_status": reasons}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Supply trusted scope rows and explicitly linked read metadata at exact UTC-second "
        "resolution. Validity uses [from_utc, until_utc); do not round ambiguous capture times. "
        "This does not authenticate certificates or establish measurement accuracy."
    ))
    parser.add_argument("--roster", required=True, type=Path,
                        help="CSV: read_id,instrument,channel,measurand")
    parser.add_argument("--evidence", required=True, type=Path,
                        help="CSV: read_id,capture_utc,certificate")
    parser.add_argument("--certificates", required=True, type=Path,
                        help="CSV: certificate,instrument,channel,measurand,from_utc,until_utc")
    args = parser.parse_args()
    try:
        result = audit(args.roster, args.evidence, args.certificates)
    except (OSError, csv.Error, ValueError):
        parser.exit(2, "invalid calibration metadata: check input schemas and declarations\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["reads_by_status"]["valid"] != result["planned_reads"])


if __name__ == "__main__":
    raise SystemExit(main())
