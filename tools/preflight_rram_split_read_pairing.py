"""Compare independently labelled pre/post read rosters without reading outcomes."""
import argparse
import csv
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


def roster(path, time_info=None):
    fields = FIELDS + TIME_FIELDS if time_info is not None else FIELDS
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("metadata input must be a regular file")
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("metadata input exceeds byte limit")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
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
                raise ValueError("timed roster requires clock, epoch and unsigned integral tick bounds")
            start, end = int(lo), int(hi)
            if start > end:
                raise ValueError("timed roster tick bounds must be ordered")
            time_info[key] = (clock, epoch), start, end
    if not result:
        raise ValueError("pre/post read roster is empty")
    return (info.st_dev, info.st_ino), result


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


def declared_timing_support(pre, post, pre_time, post_time, delay_band=None):
    counts = dict.fromkeys(("strictly_forward", "strictly_reversed", "order_unresolved",
                            "unshared_clock_or_epoch"), 0)
    delay = dict.fromkeys(("below_window", "above_window", "within_window",
                           "partially_overlaps_window", "unresolved_clock_or_order"), 0)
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
            category = ("unresolved_clock_or_order" if status != "strictly_forward" else
                        "below_window" if longest < lo else "above_window" if shortest > hi else
                        "within_window" if shortest >= lo and longest <= hi else "partially_overlaps_window")
            delay[category] += 1
    return counts, delay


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
    args = parser.parse_args()
    delay_band = None
    if args.declared_delay_ticks is not None:
        if not args.check_declared_timing or not all(INDEX.fullmatch(v) for v in args.declared_delay_ticks):
            parser.error("declared delay requires the timing audit and unsigned integral tick bounds")
        delay_band = tuple(map(int, args.declared_delay_ticks))
        if not 0 < delay_band[0] <= delay_band[1]:
            parser.error("declared delay bounds must be positive and ordered")
    pre_time = {} if args.check_declared_timing else None
    post_time = {} if args.check_declared_timing else None
    try:
        pre_file, pre = roster(args.pre_roster, pre_time)
        post_file, post = roster(args.post_roster, post_time)
        plan_file, plan = roster(args.planned_roster) if args.planned_roster is not None else (None, None)
        if pre_file == post_file or plan_file in (pre_file, post_file):
            raise ValueError("pre, post and optional planned rosters must be distinct inputs")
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
        timing, delay = declared_timing_support(pre, post, pre_time, post_time, delay_band)
        report["declared_pair_timing_support"] = timing
        passed = passed and timing["strictly_forward"] == report["exact_declared_identity_condition_pairs"]
        if delay_band is not None:
            report["declared_pair_delay_support"] = delay
            passed = passed and delay["within_window"] == report["exact_declared_identity_condition_pairs"]
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
