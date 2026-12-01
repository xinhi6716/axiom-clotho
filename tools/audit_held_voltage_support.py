"""Audit outcome-free, paired voltage support for physical-device holdouts."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
import argparse
import json
import os
import re
import stat

MAX_BYTES = 8_000_000
MAX_ROWS = 100_000
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", re.ASCII)
DECIMAL = re.compile(r"[+-]?[0-9]{1,24}(?:\.[0-9]{1,24})?", re.ASCII)
UNKNOWN = frozenset(("unknown", "unreported", "not_reported"))


def label(value):
    if type(value) is not str or not ID.fullmatch(value) or value.casefold() in UNKNOWN:
        raise ValueError("expected a resolved literal identifier")
    return value


def voltage(value):
    if type(value) is not str or not DECIMAL.fullmatch(value):
        raise ValueError("voltage must be a bounded exact signed decimal string")
    return Decimal(value)


def merge(intervals):
    united = []
    for low, high in sorted(intervals):
        if united and low <= united[-1][1]:
            united[-1] = (united[-1][0], max(high, united[-1][1]))
        else:
            united.append((low, high))
    return united


def index(intervals):
    lows, highs = zip(*intervals) if intervals else ((), ())
    return sorted(lows), sorted(highs)


def supported(edges, v):
    # All intervals within a given source device (or device/slot) were
    # merged before indexing. Its contribution can never exceed one.
    lows, highs = edges
    return bisect_right(lows, v) - bisect_left(highs, v)


def audit(doc):
    keys = {"schema_version", "voltage_unit", "minimum_other_devices", "training", "held"}
    if (type(doc) is not dict or set(doc) != keys or type(doc["schema_version"]) is not int
            or doc["schema_version"] != 1 or doc["voltage_unit"] != "V"):
        raise ValueError("expected v1 manifest with literal voltage unit V")
    floor = doc["minimum_other_devices"]
    if type(floor) is not int or not 1 <= floor <= MAX_ROWS:
        raise ValueError("invalid minimum number of other training devices")
    training = doc["training"]
    held = doc["held"]
    if (type(training) is not list or type(held) is not list
            or not 1 <= len(training) <= MAX_ROWS or not 1 <= len(held) <= MAX_ROWS):
        raise ValueError("expected bounded nonempty training and held rosters")

    by_device = defaultdict(list)
    by_slot = defaultdict(list)
    self_slot = {}
    intervals_count = 0
    for row in training:
        if type(row) is not dict or set(row) != {"device", "slot", "intervals"}:
            raise ValueError("invalid training declaration")
        key = (label(row["device"]), label(row["slot"]))
        if key in self_slot or type(row["intervals"]) is not list or not row["intervals"]:
            raise ValueError("missing intervals or duplicate training device/slot")
        intervals_count += len(row["intervals"])
        if intervals_count > MAX_ROWS:
            raise ValueError("training interval limit exceeded")
        intervals = []
        for endpoints in row["intervals"]:
            if type(endpoints) is not list or len(endpoints) != 2:
                raise ValueError("invalid interval shape")
            lo, hi = map(voltage, endpoints)
            if lo > hi:
                raise ValueError("interval bounds must be ordered")
            intervals.append((lo, hi))
        united = merge(intervals)
        self_slot[key] = index(united)
        by_slot[key[1]].extend(united)
        by_device[key[0]].extend(united)

    by_device = {device: merge(xs) for device, xs in by_device.items()}
    self_pooled = {device: index(xs) for device, xs in by_device.items()}
    pooled = index([edge for xs in by_device.values() for edge in xs])
    conditioned = {slot: index(xs) for slot, xs in by_slot.items()}

    empty = ((), ())
    pairs = Counter()
    per_device = defaultdict(lambda: [0, 0])
    held_keys = set()
    all_queries = 0
    for row in held:
        if type(row) is not dict or set(row) != {"device", "slot", "voltages"}:
            raise ValueError("invalid held declaration")
        device, slot = label(row["device"]), label(row["slot"])
        key = device, slot
        if key in held_keys or type(row["voltages"]) is not list or not row["voltages"]:
            raise ValueError("missing queries or duplicate held device/slot")
        held_keys.add(key)
        all_queries += len(row["voltages"])
        if all_queries > MAX_ROWS:
            raise ValueError("held query limit exceeded")
        per_device[device][0] += len(row["voltages"])
        for raw_v in row["voltages"]:
            if raw_v is None:
                pairs["missing_voltage"] += 1
                continue
            v = voltage(raw_v)
            p = supported(pooled, v) - supported(self_pooled.get(device, empty), v)
            s = supported(conditioned.get(slot, empty), v) - supported(self_slot.get(key, empty), v)
            if s >= floor:
                pairs["both_supported"] += 1
                per_device[device][1] += 1
            elif p >= floor:
                pairs["pooled_only_supported"] += 1
            else:
                pairs["neither_supported"] += 1
    groups = Counter("none" if done == 0 else "full" if done == total else "partial"
                     for total, done in per_device.values())
    return {
        "schema_version": 1,
        "minimum_other_devices": floor,
        "held_points": all_queries,
        "held_devices": len(per_device),
        "point_support": {key: pairs[key] for key in ("both_supported", "pooled_only_supported",
                                                    "neither_supported", "missing_voltage")},
        "paired_support_by_device": {key: groups[key] for key in ("full", "partial", "none")},
    }


def unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="frozen outcome-free v1 JSON manifest")
    args = parser.parse_args()
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(args.manifest, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest must be a regular file")
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("manifest exceeds byte limit")
        receipt = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys))
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid voltage support manifest\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["point_support"]["both_supported"] == receipt["held_points"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
