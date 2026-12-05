"""Audit outcome-free, paired voltage support for physical-device holdouts.

By default each held query excludes its own device from the donor pool.
Use --external-cohort for one fixed training/held split with no literal
device ID in common. This does not verify physical identity behind IDs.

With --fixed-grid-donors (v2), each held device/slot row's declared voltage
list is its frozen sampled grid. A donor retains its role across that grid;
an alternate donor may use a different non-target slot at each coordinate.
A null voltage leaves the whole row unresolved. The audit proves neither
support between grid points nor statistical or physical independence.
"""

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
MAX_FIXED_GRID_CHECKS = 1_000_000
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


def alternate_counts(slot_intervals, queries):
    # A device with >=2 active slots is an alternate donor for any slot.
    # With exactly one active slot it serves all but that slot. Each
    # merged device/slot interval is active at most once at a query.
    starts = sorted((lo, device, slot) for (device, slot), intervals
                    in slot_intervals.items() for lo, _ in intervals)
    ends = sorted((hi, device, slot) for (device, slot), intervals
                  in slot_intervals.items() for _, hi in intervals)
    active = {}
    sole = Counter()
    first_start = first_end = 0

    def change(device, slot, delta):
        slots = active.setdefault(device, Counter())
        if len(slots) == 1:
            sole[next(iter(slots))] -= 1
        slots[slot] += delta
        if slots[slot] == 0:
            del slots[slot]
        if len(slots) == 1:
            sole[next(iter(slots))] += 1
        elif not slots:
            del active[device]

    result = {}
    for v, device, slot in sorted(queries):
        while first_start < len(starts) and starts[first_start][0] <= v:
            _, donor, donor_slot = starts[first_start]
            change(donor, donor_slot, 1)
            first_start += 1
        while first_end < len(ends) and ends[first_end][0] < v:
            _, donor, donor_slot = ends[first_end]
            change(donor, donor_slot, -1)
            first_end += 1
        own = active.get(device, ())
        result[v, device, slot] = len(active) - sole[slot] - (
            len(own) > int(slot in own))
    return result


def fixed_grid_counts(rows, training_slots, same_floor, alternate_floor):
    # Bound cross-product probes before searching, without counting null rows
    # as resolved or allowing an omitted coordinate to narrow the grid.
    work = len(training_slots) * sum(len(grid) for _, _, grid in rows if None not in grid)
    if work > MAX_FIXED_GRID_CHECKS:
        raise ValueError("fixed sampled-grid donor work limit exceeded")
    counts = dict.fromkeys(("meets_floors", "union_below_combined_floor",
                           "marginal_floor_not_met", "unknown_grid_voltage"), 0)
    for held_device, target_slot, grid in rows:
        if None in grid:
            counts["unknown_grid_voltage"] += 1
            continue
        fixed_same = fixed_alt = None
        for v in grid:
            same, alt = set(), set()
            for (donor, slot), edges in training_slots.items():
                if donor != held_device and supported(edges, v):
                    (same if slot == target_slot else alt).add(donor)
            if fixed_same is None:
                fixed_same, fixed_alt = same, alt
            else:
                fixed_same.intersection_update(same)
                fixed_alt.intersection_update(alt)
            if len(fixed_same) < same_floor or len(fixed_alt) < alternate_floor:
                break  # Further intersections cannot restore a marginal.
        if len(fixed_same) < same_floor or len(fixed_alt) < alternate_floor:
            counts["marginal_floor_not_met"] += 1
        elif len(fixed_same | fixed_alt) < same_floor + alternate_floor:
            counts["union_below_combined_floor"] += 1
        else:
            counts["meets_floors"] += 1
    return counts


class ExternalCohortOverlap(ValueError):
    """Declared training and external cohort device rosters overlap."""


def audit(doc, *, external_cohort=False, distinct_donors=False, fixed_grid_donors=False):
    keys = {"schema_version", "voltage_unit", "minimum_other_devices", "training", "held"}
    if type(doc) is not dict or type(doc.get("schema_version")) is not int:
        raise ValueError("expected a versioned manifest")
    version = doc["schema_version"]
    if version == 2:
        keys.add("minimum_alternate_devices")
    if version not in (1, 2) or set(doc) != keys or doc["voltage_unit"] != "V":
        raise ValueError("expected v1 or v2 manifest with literal voltage unit V")
    if (distinct_donors or fixed_grid_donors) and version != 2:
        raise ValueError("distinct donor allocation requires manifest v2")
    alternate_floor = doc.get("minimum_alternate_devices")
    if version == 2 and (type(alternate_floor) is not int
                         or not 1 <= alternate_floor <= MAX_ROWS):
        raise ValueError("invalid minimum number of alternate training devices")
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
    slot_intervals = {}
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
        if version == 2:
            slot_intervals[key] = united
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
    paired_queries = Counter()
    pooled_by_query = {}
    fixed_rows = []
    for row in held:
        if type(row) is not dict or set(row) != {"device", "slot", "voltages"}:
            raise ValueError("invalid held declaration")
        device, slot = label(row["device"]), label(row["slot"])
        if external_cohort and device in by_device:
            raise ExternalCohortOverlap(
                "training and external cohort share at least one literal device ID")
        key = device, slot
        if key in held_keys or type(row["voltages"]) is not list or not row["voltages"]:
            raise ValueError("missing queries or duplicate held device/slot")
        held_keys.add(key)
        all_queries += len(row["voltages"])
        if all_queries > MAX_ROWS:
            raise ValueError("held query limit exceeded")
        per_device[device][0] += len(row["voltages"])
        if fixed_grid_donors:
            # Repeated sampled voltages do not increase whole-grid support.
            # The legacy point denominator still counts each declared entry.
            grid = dict.fromkeys(voltage(v) if v is not None else None for v in row["voltages"])
            fixed_rows.append((device, slot, grid))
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
                if version == 2:
                    query = (v, device, slot)
                    paired_queries[query] += 1
                    if distinct_donors:
                        pooled_by_query[query] = p
            elif p >= floor:
                pairs["pooled_only_supported"] += 1
            else:
                pairs["neither_supported"] += 1
    groups = completion(per_device.values())
    receipt = {
        "schema_version": version,
        "minimum_other_devices": floor,
        "held_points": all_queries,
        "held_devices": len(per_device),
        "point_support": {key: pairs[key] for key in ("both_supported", "pooled_only_supported",
                                                    "neither_supported", "missing_voltage")},
        "paired_support_by_device": groups,
    }
    if external_cohort:
        receipt["cohort_mode"] = "DISJOINT_EXTERNAL_LITERAL_DEVICE_IDS"
    if version == 2:
        bins = Counter()
        informative = Counter()
        allocated = Counter()
        allocation_by_device = Counter()
        for key, count in alternate_counts(slot_intervals, paired_queries).items():
            if count >= alternate_floor:
                bins["meets_floor"] += paired_queries[key]
                informative[key[1]] += paired_queries[key]
                if distinct_donors:
                    # Two role pools: after each marginal meets its quota,
                    # Hall's remaining constraint is the combined quota.
                    if pooled_by_query[key] >= floor + alternate_floor:
                        allocated["meets_floors"] += paired_queries[key]
                        allocation_by_device[key[1]] += paired_queries[key]
                    else:
                        allocated["union_below_combined_floor"] += paired_queries[key]
            else:
                bins["zero" if count == 0 else "below_floor"] += paired_queries[key]
        receipt.update(
            minimum_alternate_devices=alternate_floor,
            alternate_support={
                "meets_floor": bins["meets_floor"],
                "zero": bins["zero"],
                "below_floor": bins["below_floor"],
                "not_paired": all_queries - pairs["both_supported"],
            },
            informative_support_by_device=completion(
                (total, informative[device]) for device, (total, _) in per_device.items()),
        )
        if distinct_donors:
            receipt.update(
                donor_allocation_mode="DISTINCT_LITERAL_IDS_PER_VOLTAGE_QUERY",
                distinct_donor_support={
                    "meets_floors": allocated["meets_floors"],
                    "union_below_combined_floor": allocated["union_below_combined_floor"],
                    "marginal_floor_not_met": all_queries - bins["meets_floor"],
                },
                distinct_donor_support_by_device=completion(
                    (total, allocation_by_device[device])
                    for device, (total, _) in per_device.items()),
            )
    if fixed_grid_donors:
        receipt.update(
            fixed_grid_donor_mode="FIXED_DISJOINT_LITERAL_IDS_PER_HELD_DEVICE_SLOT_SAMPLED_GRID",
            fixed_grid_donor_support=fixed_grid_counts(fixed_rows, self_slot, floor, alternate_floor),
            fixed_grid_held_rows=len(fixed_rows),
        )
    return receipt


def completion(groups):
    counts = Counter("none" if done == 0 else "full" if done == total else "partial"
                     for total, done in groups)
    return {key: counts[key] for key in ("full", "partial", "none")}


def unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="frozen outcome-free v1 or v2 JSON manifest")
    parser.add_argument("--external-cohort", action="store_true",
                        help="require disjoint training and held literal IDs across all slots")
    parser.add_argument("--distinct-donors", action="store_true",
                        help="v2 only: require separate literal donor IDs for each role per query")
    parser.add_argument("--fixed-grid-donors", action="store_true",
                        help="v2 only: require the same respective donor IDs across each held grid")
    args = parser.parse_args()
    try:
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(args.manifest, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest must be a regular file")
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("manifest exceeds byte limit")
        receipt = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys),
                        external_cohort=args.external_cohort, distinct_donors=args.distinct_donors,
                        fixed_grid_donors=args.fixed_grid_donors)
    except ExternalCohortOverlap as exc:
        parser.exit(2, f"error: {exc}\n")
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid voltage support manifest\n")
    print(json.dumps(receipt, sort_keys=True))
    complete = (receipt["alternate_support"]["meets_floor"] if receipt["schema_version"] == 2
                else receipt["point_support"]["both_supported"])
    if args.distinct_donors:
        complete = receipt["distinct_donor_support"]["meets_floors"]
    if args.fixed_grid_donors:
        return int(receipt["fixed_grid_donor_support"]["meets_floors"] != receipt["fixed_grid_held_rows"])
    return 0 if complete == receipt["held_points"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
