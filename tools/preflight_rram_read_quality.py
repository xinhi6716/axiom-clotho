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


def audit(plan_path, quality_path, *, require_profile=False):
    profile_field = ("profile",) if require_profile else ()
    plan = {}
    for row in records(plan_path, ("pair", "expected_range") + profile_field):
        key = row["pair"]
        if key in plan or row["expected_range"] == "unknown":
            raise ValueError
        profile = row.get("profile")
        if require_profile and profile.casefold() == "unknown":
            raise ValueError
        plan[key] = row["expected_range"], profile
    if not plan:
        raise ValueError
    reads = {}
    for row in records(quality_path, ("pair", "role", "status", "range") + profile_field):
        pair, role = row["pair"], row["role"]
        if (pair not in plan or role not in {"early", "late"}
                or (pair, role) in reads):
            raise ValueError
        reads[pair, role] = (status_flags(row["status"]), row["range"], row.get("profile"))

    reasons = dict.fromkeys(("missing_read", "unknown_status", "compliance", "overrange",
                             "settling", "unknown_range", "unexpected_range", "range_changed"), 0)
    complete = complete_with_profile = 0
    profiles = dict.fromkeys(("complete", "missing_read", "unknown_profile", "different_profile"), 0)
    for pair, (expected_range, expected_profile) in plan.items():
        flags = set()
        known_ranges = set()
        actual_profiles = []
        for role in ("early", "late"):
            if (pair, role) not in reads:
                flags.add("missing_read")
                continue
            read_flags, read_range, profile = reads[pair, role]
            if require_profile:
                actual_profiles.append(profile)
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
        if require_profile:
            profile_status = ("missing_read" if len(actual_profiles) != 2 else
                              "unknown_profile" if any(p.casefold() == "unknown" for p in actual_profiles) else
                              "different_profile" if any(p != expected_profile for p in actual_profiles)
                              else "complete")
            profiles[profile_status] += 1
            complete_with_profile += not flags and profile_status == "complete"
    result = {"planned_pairs": len(plan), "pairs_matching_status_and_range": complete,
              "pairs_by_reason_nonexclusive": reasons}
    if require_profile:
        result.update(pairs_by_profile_status=profiles,
                      pairs_matching_status_range_and_profile=complete_with_profile)
    return result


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
    parser.add_argument("--require-profile", action="store_true",
                        help="require a final profile column in both CSVs; compare actual profiles "
                             "to the independently planned instrument-settings identity")
    args = parser.parse_args()
    try:
        result = audit(args.plan, args.quality, require_profile=args.require_profile)
    except (ValueError, OSError, csv.Error):
        parser.exit(2, "invalid read-quality metadata: check input schemas and pair declarations\n")
    print(json.dumps(result, sort_keys=True))
    gate = ("pairs_matching_status_range_and_profile" if args.require_profile
            else "pairs_matching_status_and_range")
    return int(result["planned_pairs"] != result[gate])


if __name__ == "__main__":
    raise SystemExit(main())
