"""Report simultaneous empirical I–V path coverage on a frozen attempted roster."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
import os
import re
import stat

MAX_BYTES = 16_000_000
MAX_ROWS = 100_000
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", re.ASCII)
NUMBER = re.compile(r"[+-]?[0-9]{1,24}(?:\.[0-9]{1,24})?", re.ASCII)
DIGEST = re.compile(r"[0-9a-f]{64}", re.ASCII)
PLAN_FIELDS = {"device", "branch", "step", "voltage_v"}
RESULT_FIELDS = PLAN_FIELDS | {"observed_a", "lower_a", "upper_a"}
STATUSES = ("covered", "miss", "missing_row", "missing_observation",
            "missing_interval", "missing_observation_and_interval")


def literal(x):
    if (type(x) is not str or not ID.fullmatch(x)
            or x.casefold() in {"unknown", "unreported", "not_reported"}):
        raise ValueError("invalid identifier")
    return x


def decimal(x):
    if type(x) is not str or not NUMBER.fullmatch(x):
        raise ValueError("expected a bounded decimal string")
    return Decimal(x)


def coordinate(row, fields):
    if type(row) is not dict or row.keys() != fields:
        raise ValueError("unexpected row schema")
    step = row["step"]
    if type(step) is not int or not 0 <= step < 2**31:
        raise ValueError("invalid step")
    key = (literal(row["device"]), literal(row["branch"]), step)
    return key, decimal(row["voltage_v"])


def exact_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def bounded_int(token):
    if len(token) > 11:
        raise ValueError("integer too long")
    return int(token)


def invalid_number(token):
    raise ValueError("use decimal strings for measurements")


def parse(raw, field, extra, minimum):
    if type(raw) is not bytes or len(raw) > MAX_BYTES:
        raise ValueError("input exceeds byte limit")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=exact_object,
                     parse_int=bounded_int, parse_float=invalid_number,
                     parse_constant=invalid_number)
    if (type(doc) is not dict or doc.keys() != {"schema_version", field} | extra
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or type(doc[field]) is not list or not minimum <= len(doc[field]) <= MAX_ROWS):
        raise ValueError("unexpected document schema")
    return doc


def audit(roster_raw, results_raw, expected_roster_sha256):
    """Return aggregate counts; both files and externally pinned roster hash are required."""
    if type(expected_roster_sha256) is not str or not DIGEST.fullmatch(expected_roster_sha256):
        raise ValueError("invalid pinned roster digest")
    plan = parse(roster_raw, "attempted", set(), 1)
    if sha256(roster_raw).hexdigest() != expected_roster_sha256:
        raise ValueError("roster digest mismatch")
    results = parse(results_raw, "results", {"roster_sha256"}, 0)
    if results["roster_sha256"] != expected_roster_sha256:
        raise ValueError("results refer to a different roster")

    roster = {}
    for row in plan["attempted"]:
        key, voltage = coordinate(row, PLAN_FIELDS)
        if key in roster:
            raise ValueError("duplicate planned coordinate")
        roster[key] = voltage

    scored = {}
    for row in results["results"]:
        key, voltage = coordinate(row, RESULT_FIELDS)
        if key in scored or key not in roster or roster[key] != voltage:
            raise ValueError("duplicate, unplanned, or voltage-mismatched result")
        y = None if row["observed_a"] is None else decimal(row["observed_a"])
        low = None if row["lower_a"] is None else decimal(row["lower_a"])
        high = None if row["upper_a"] is None else decimal(row["upper_a"])
        if (low is None) != (high is None) or (low is not None and low > high):
            raise ValueError("invalid interval")
        if y is None:
            scored[key] = ("missing_observation_and_interval" if low is None
                           else "missing_observation")
        elif low is None:
            scored[key] = "missing_interval"
        else:
            scored[key] = "covered" if low <= y <= high else "miss"

    points = Counter()
    devices = defaultdict(set)
    for key in roster:
        status = scored.get(key, "missing_row")
        points[status] += 1
        devices[key[0]].add(status)
    paths = Counter("known_miss" if "miss" in statuses
                    else "all_covered" if statuses == {"covered"}
                    else "indeterminate"
                    for statuses in devices.values())

    return {
        "schema_version": 1,
        "roster_sha256": expected_roster_sha256,
        "results_sha256": sha256(results_raw).hexdigest(),
        "attempted_points": len(roster),
        "scored_points": points["covered"] + points["miss"],
        "attempted_devices": len(devices),
        "points": {status: points[status] for status in STATUSES},
        "device_paths": {status: paths[status] for status in
                         ("all_covered", "known_miss", "indeterminate")},
        "device_coverage_bound_counts": {
            "lower_successes": paths["all_covered"],
            "upper_successes": paths["all_covered"] + paths["indeterminate"],
            "denominator": len(devices),
        },
    }


def load(path):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("expected regular file")
        return stream.read(MAX_BYTES + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster")
    parser.add_argument("results")
    parser.add_argument("--expected-roster-sha256", required=True)
    args = parser.parse_args()
    try:
        receipt = audit(load(args.roster), load(args.results),
                        args.expected_roster_sha256)
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid path coverage inputs\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
