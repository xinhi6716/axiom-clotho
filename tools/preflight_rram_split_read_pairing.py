"""Compare independently labelled pre/post read rosters without reading outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import re
import stat

FIELDS = ("chip", "address", "lane", "episode", "condition")
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)
INDEX = re.compile(r"[0-9]{1,18}", re.ASCII)
MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 100_000


TIME_FIELDS = ("clock", "epoch", "earliest_tick", "latest_tick")


def metadata_csv(path):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("metadata input must be a regular file")
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("metadata input exceeds byte limit")
    return ((info.st_dev, info.st_ino),
            csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True))


def clock_rates(path, *, bounded=False):
    identity, reader = metadata_csv(path)
    fields = ("min_ticks_per_second", "max_ticks_per_second") if bounded else ("ticks_per_second",)
    expected = ["clock", "epoch", *fields]
    if next(reader, []) != expected:
        raise ValueError(f"clock rate manifest requires {','.join(expected)}")
    rates = {}
    for n, row in enumerate(reader, 1):
        if n > MAX_ROWS or len(row) != len(expected):
            raise ValueError("clock rate manifest exceeds row limit or has wrong field count")
        clock, epoch, *raw = row
        if (not TOKEN.fullmatch(clock) or not TOKEN.fullmatch(epoch)
                or not all(INDEX.fullmatch(rate) and int(rate) > 0 for rate in raw)
                or (clock, epoch) in rates):
            raise ValueError("clock rate manifest requires unique identities and positive integral rates")
        low, high = int(raw[0]), int(raw[-1])
        if low > high:
            raise ValueError("clock rate bounds must be ordered")
        rates[clock, epoch] = low, high
    if not rates:
        raise ValueError("clock rate manifest is empty")
    return identity, rates


def roster(path, time_info=None):
    fields = FIELDS + TIME_FIELDS if time_info is not None else FIELDS
    identity, reader = metadata_csv(path)
    header = next(reader, [])
    if len(header) != len(fields) or set(header) != set(fields):
        if time_info is not None:
            raise ValueError("timed rosters require the identity and four timing columns; omit read values")
        raise ValueError("pre/post rosters require exactly chip,address,lane,episode,condition; omit read values")
    cols = [header.index(name) for name in FIELDS]
    time_cols = [header.index(name) for name in TIME_FIELDS] if time_info is not None else []
    result = {}
    for n, row in enumerate(reader, 1):
        if n > MAX_ROWS or len(row) != len(fields):
            raise ValueError("row limit exceeded or wrong field count")
        chip, address, lane, episode, condition = (row[i] for i in cols)
        if not all(TOKEN.fullmatch(v) for v in (chip, episode, condition)):
            raise ValueError("invalid or missing declared chip, episode, or condition")
        if not INDEX.fullmatch(address) or not INDEX.fullmatch(lane):
            raise ValueError("address and lane require unsigned decimal indices")
        key = chip, int(address), int(lane), episode
        if key in result:
            raise ValueError("duplicate chip/address/lane/episode prevents one-to-one pairing")
        result[key] = condition
        if time_info is not None:
            clock, epoch, lo, hi = (row[i] for i in time_cols)
            if not all(TOKEN.fullmatch(v) for v in (clock, epoch)) or not all(
                    INDEX.fullmatch(v) for v in (lo, hi)):
                raise ValueError("timed roster requires clock, epoch and unsigned integral bounds")
            start, end = int(lo), int(hi)
            if start > end:
                raise ValueError("timed roster tick bounds must be ordered")
            time_info[key] = (clock, epoch), start, end
    if not result:
        raise ValueError("pre/post read roster is empty")
    return identity, result


def pair_support(pre, post):
    shared = pre.keys() & post.keys()
    conflicts = sum(pre[key] != post[key] for key in shared)
    return {
        "schema": "clotho.rram_split_read_pairing.v1",
        "pre_declared_rows": len(pre),
        "post_declared_rows": len(post),
        "pre_only_identities": len(pre.keys() - post.keys()),
        "post_only_identities": len(post.keys() - pre.keys()),
        "same_identity_conflicting_condition": conflicts,
        "exact_declared_identity_condition_pairs": len(shared) - conflicts,
        "all_declared_rows_pair_exactly": len(shared) == len(pre) == len(post) and not conflicts,
        "physical_pairing_verified": False,
    }


def planned_support(plan, pre, post):
    def side(observed):
        return {
            "missing_identities": len(plan.keys() - observed.keys()),
            "unplanned_identities": len(observed.keys() - plan.keys()),
            "condition_mismatches": sum(plan[key] != observed[key]
                                        for key in plan.keys() & observed.keys()),
        }

    exact = sum(key in pre and key in post and plan[key] == pre[key] == post[key]
                for key in plan)
    return {
        "planned_rows": len(plan),
        "exact_planned_pairs": exact,
        "pre": side(pre),
        "post": side(post),
        "all_planned_rows_and_only_planned_rows_pair_exactly": exact == len(plan) == len(pre) == len(post),
    }


def declared_timing_support(pre, post, pre_time, post_time, delay_band=None, rates=None):
    counts = dict.fromkeys(("strictly_forward", "strictly_reversed", "order_unresolved",
                            "unshared_clock_or_epoch"), 0)
    delay = dict.fromkeys(("below_window", "above_window", "within_window",
                           "partially_overlaps_window", "unresolved_clock_or_order"), 0)
    if rates is not None:
        delay["missing_declared_clock_rate"] = 0
    for key in pre.keys() & post.keys():
        if pre[key] != post[key]:
            continue
        pre_source, pre_lo, pre_hi = pre_time[key]
        post_source, post_lo, post_hi = post_time[key]
        status = ("unshared_clock_or_epoch" if pre_source != post_source else
                  "strictly_forward" if pre_hi < post_lo else
                  "strictly_reversed" if post_hi < pre_lo else "order_unresolved")
        counts[status] += 1
        if delay_band is not None:
            lo, hi = delay_band
            shortest, longest = post_lo - pre_hi, post_hi - pre_lo
            if status != "strictly_forward":
                category = "unresolved_clock_or_order"
            elif rates is not None and pre_source not in rates:
                category = "missing_declared_clock_rate"
            else:
                if rates is not None:
                    # Fastest clock gives the minimum physical delay; slowest
                    # gives the maximum. Keep all comparisons exact at the
                    # closed boundaries, without converting to float or rounding.
                    slow, fast = rates[pre_source]
                    shortest *= 1_000_000_000
                    longest *= 1_000_000_000
                else:
                    slow = fast = 1
                category = ("below_window" if longest < lo * slow else
                            "above_window" if shortest > hi * fast else
                            "within_window" if shortest >= lo * fast and longest <= hi * slow else
                            "partially_overlaps_window")
            delay[category] += 1
    return counts, delay


def shared_clock_rate_status(delays, band, certified_rate):
    """Classify clock-wide feasibility for strictly forward tick intervals."""
    lo, hi = band
    slow, fast = certified_rate
    possible_low, possible_high = Fraction(slow), Fraction(fast)
    robust = True
    impossible_pair = False
    for shortest, longest in delays:
        # A physical delay inside [lo,hi] exists iff the realized-rate
        # tick band intersects [shortest,longest]. Rate is positive.
        lower = Fraction(shortest * 1_000_000_000, hi)
        upper = Fraction(longest * 1_000_000_000, lo)
        impossible_pair |= max(slow, lower) > min(fast, upper)
        possible_low, possible_high = max(possible_low, lower), min(possible_high, upper)
        robust &= (shortest * 1_000_000_000 >= lo * fast
                   and longest * 1_000_000_000 <= hi * slow)
    if impossible_pair:
        return "some_pair_has_no_feasible_rate"
    if possible_low > possible_high:
        return "individually_possible_no_common_rate"
    return "all_certified_rates_robust" if robust else "common_rate_possible_not_robust"


def shared_clock_rate_support(pre, post, pre_time, post_time, delay_band, rates):
    groups = defaultdict(list)
    excluded = 0
    for key in pre.keys() & post.keys():
        if pre[key] != post[key]:
            continue
        before, start_low, start_high = pre_time[key]
        after, end_low, end_high = post_time[key]
        unresolved = any(label.casefold() in {"unknown", "unreported", "not_reported"}
                         for label in before)
        if unresolved or before != after or before not in rates or start_high >= end_low:
            excluded += 1
            continue
        groups[before].append((end_low - start_high, end_high - start_low))
    counts = Counter(shared_clock_rate_status(delays, delay_band, rates[scope])
                     for scope, delays in groups.items())
    return {
        "eligible_forward_pairs": sum(map(len, groups.values())),
        "excluded_matched_pairs_no_rate_or_resolved_clock_order": excluded,
        "eligible_clock_epochs": len(groups),
        "clock_epochs_by_status": dict(sorted(counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Each roster's identity must come from its own source acquisition metadata. "
        "Do not generate lane labels from row order or copy one roster for both reads. "
        "Matching declarations do not verify physical lineage or elapsed time."
    ))
    parser.add_argument("--pre-roster", type=Path, required=True)
    parser.add_argument("--post-roster", type=Path, required=True)
    parser.add_argument("--planned-roster", type=Path,
                        help="independent frozen plan with the same metadata columns")
    parser.add_argument("--check-declared-timing", action="store_true",
                        help="require clock,epoch,earliest_tick,latest_tick fields in both captures; "
                             "bounds must be certified comparable within one clock epoch")
    parser.add_argument("--declared-delay-ticks", nargs=2, metavar=("MIN", "MAX"),
                        help="require the entire possible forward delay in a closed tick window; "
                             "the tick unit must be consistent across all audited clock epochs")
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument("--clock-rate-manifest", type=Path,
                           help="separate certified exact clock,epoch,ticks_per_second CSV")
    manifests.add_argument("--clock-rate-bounds-manifest", type=Path,
                           help="separate clock,epoch,min_ticks_per_second,max_ticks_per_second CSV; "
                                "each bound must apply over the entire interval between captures")
    parser.add_argument("--declared-delay-ns", nargs=2, metavar=("MIN", "MAX"),
                        help="closed physical delay window using independent clock-rate certification")
    parser.add_argument("--diagnose-shared-clock-rate", action="store_true",
                        help="diagnose whether each clock/epoch can use one rate for all eligible pairs; "
                             "requires rate bounds and nanosecond timing gate")
    args = parser.parse_args()
    if args.diagnose_shared_clock_rate and args.clock_rate_bounds_manifest is None:
        parser.error("shared clock rate diagnostic requires a bounded rate manifest")
    manifest = args.clock_rate_manifest or args.clock_rate_bounds_manifest
    if (manifest is None) != (args.declared_delay_ns is None):
        parser.error("physical delay requires both clock-rate manifest and nanosecond bounds")
    if args.declared_delay_ns is not None and args.declared_delay_ticks is not None:
        parser.error("tick and nanosecond delay windows are mutually exclusive")
    delay_band = None
    band_arg = args.declared_delay_ticks or args.declared_delay_ns
    if band_arg is not None:
        if not args.check_declared_timing or not all(INDEX.fullmatch(v) for v in band_arg):
            parser.error("declared delay requires the timing audit and unsigned integral bounds")
        delay_band = tuple(map(int, band_arg))
        if not 0 < delay_band[0] <= delay_band[1]:
            parser.error("declared delay bounds must be positive and ordered")
    pre_time = {} if args.check_declared_timing else None
    post_time = {} if args.check_declared_timing else None
    try:
        pre_file, pre = roster(args.pre_roster, pre_time)
        post_file, post = roster(args.post_roster, post_time)
        plan_file, plan = roster(args.planned_roster) if args.planned_roster is not None else (None, None)
        rate_file, rates = (clock_rates(manifest, bounded=args.clock_rate_bounds_manifest is not None)
                            if manifest is not None else (None, None))
        inputs = [f for f in (pre_file, post_file, plan_file, rate_file) if f is not None]
        if len(set(inputs)) != len(inputs):
            raise ValueError("rosters and clock rate manifest must be distinct inputs")
    except (OSError, UnicodeError, csv.Error):
        parser.exit(2, "error: could not read UTF-8 roster CSV\n")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    report = pair_support(pre, post)
    passed = report["all_declared_rows_pair_exactly"]
    if plan is not None:
        support = planned_support(plan, pre, post)
        report["planned_support"] = support
        passed = support["all_planned_rows_and_only_planned_rows_pair_exactly"]
    if args.check_declared_timing:
        timing, delay = declared_timing_support(pre, post, pre_time, post_time, delay_band, rates)
        report["declared_pair_timing_support"] = timing
        passed = passed and timing["strictly_forward"] == report["exact_declared_identity_condition_pairs"]
        if delay_band is not None:
            key = "declared_pair_delay_ns_support" if rates is not None else "declared_pair_delay_support"
            report[key] = delay
            if args.clock_rate_bounds_manifest is not None:
                report["declared_clock_rate_model"] = "bounded_over_capture_interval"
            passed = passed and delay["within_window"] == report["exact_declared_identity_condition_pairs"]
    if args.diagnose_shared_clock_rate:
        report["shared_clock_rate_support"] = shared_clock_rate_support(
            pre, post, pre_time, post_time, delay_band, rates)
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
