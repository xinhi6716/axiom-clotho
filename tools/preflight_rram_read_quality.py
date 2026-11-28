"""Check status and range metadata for declared early/late read pairs."""
import argparse
import csv
import json
from pathlib import Path


FAULTS = {"compliance", "overrange", "settling"}


def status_flags(status):
    if status == "settled":
        return set()
    if status == "unknown":
        return {"unknown_status"}
    tokens = status.split("+")
    flags = set(tokens)
    if len(flags) != len(tokens) or not flags <= FAULTS:
        raise ValueError
    return flags


def records(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(fields):
            raise ValueError
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError
            yield row


def audit(plan_path, quality_path):
    plan = {}
    for row in records(plan_path, ("pair", "expected_range")):
        key = row["pair"]
        if key in plan or row["expected_range"] == "unknown":
            raise ValueError
        plan[key] = row["expected_range"]
    if not plan:
        raise ValueError
    reads = {}
    for row in records(quality_path, ("pair", "role", "status", "range")):
        pair, role = row["pair"], row["role"]
        if (pair not in plan or role not in {"early", "late"}
                or (pair, role) in reads):
            raise ValueError
        reads[pair, role] = (status_flags(row["status"]), row["range"])

    reasons = dict.fromkeys(("missing_read", "unknown_status", "compliance", "overrange",
                             "settling", "unknown_range", "unexpected_range", "range_changed"), 0)
    complete = 0
    for pair, expected_range in plan.items():
        flags = set()
        known_ranges = set()
        for role in ("early", "late"):
            if (pair, role) not in reads:
                flags.add("missing_read")
                continue
            read_flags, read_range = reads[pair, role]
            flags.update(read_flags)
            if read_range == "unknown":
                flags.add("unknown_range")
            else:
                known_ranges.add(read_range)
                if read_range != expected_range:
                    flags.add("unexpected_range")
        if len(known_ranges) > 1:
            flags.add("range_changed")
        for flag in flags:
            reasons[flag] += 1
        complete += not flags
    return {"planned_pairs": len(plan), "pairs_matching_status_and_range": complete,
            "pairs_by_reason_nonexclusive": reasons}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Inputs must be normalized from documented native status codes. "
        "Range labels must denote the same instrument mapping in plan and logs. "
        "Matching labels do not rule out unlogged transient range changes. "
        "This check does not establish physical eligibility."
    ))
    parser.add_argument("--plan", required=True, type=Path,
                        help="CSV: pair,expected_range")
    parser.add_argument("--quality", required=True, type=Path,
                        help="CSV: pair,role,status,range; role early/late; status settled, unknown, or one or "
                             "more distinct faults joined by + (compliance/overrange/settling)")
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.quality)
    except (ValueError, OSError, csv.Error):
        parser.exit(2, "invalid read-quality metadata: check input schemas and pair declarations\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["planned_pairs"] != result["pairs_matching_status_and_range"])


if __name__ == "__main__":
    raise SystemExit(main())
