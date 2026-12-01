"""Audit explicitly mapped RRAM events. Read-only; emits aggregate counts."""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import re
import stat

FIELDS = ("chip", "cell", "episode", "transition", "event_index", "kind",
          "voltage_V", "width_s", "conductance_S", "protocol")
ROLES = ("pre_read", "write", "post_read")
ACTION_FIELDS = ("protocol", "read_voltage_V", "write_voltage_V", "write_width_s")
IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)
INDEX = re.compile(r"[0-9]{1,18}", re.ASCII)
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 100_000


def number(raw, positive=False):
    if len(raw) > 64 or not NUMBER.fullmatch(raw):
        return None
    val = float(raw)
    if not math.isfinite(val) or not 1e-150 <= abs(val) <= 1e150:
        return None
    return val if not positive or val > 0 else None


def coverage(entries):
    """Summarize shared declared conditions without publishing their labels."""
    by_condition = defaultdict(Counter)
    for signature, chip in entries:
        by_condition[signature][chip] += 1
    return {
        "declared_strata": len(by_condition),
        "multi_chip_strata": sum(len(chips) >= 2 for chips in by_condition.values()),
        "eligible_transitions_in_multi_chip_strata": sum(
            sum(chips.values()) for chips in by_condition.values() if len(chips) >= 2
        ),
    }


def joint_chip_support(entries, chips):
    """Distinguish pairwise support from one exact action shared by every declared chip."""
    support = defaultdict(set)
    for signature, chip in entries:
        support[signature].add(chip)
    histogram = Counter(map(len, support.values()))
    full = sum(len(covered) == len(chips) for covered in support.values())
    return {
        "declared_chip_denominator": len(chips),
        "exact_action_strata_by_distinct_chip_count": {
            str(count): strata for count, strata in sorted(histogram.items())
        },
        "exact_action_strata_supported_by_all_declared_chips": full,
    }


def exact_action_cell_depth(entries, chips, minimum, *, planned_actions=()):
    """Count exact actions by their smallest declared distinct-cell count across chips.

    Missing chips contribute zero; fully unobserved actions also contribute
    zero when a frozen action plan declares them. These are labels, not
    independently acquired physical replicates.
    """
    support = {signature: {} for signature in planned_actions}
    for signature, (chip, cell) in entries:
        support.setdefault(signature, {}).setdefault(chip, set()).add(cell)
    depths = Counter(
        min(map(len, by_chip.values())) if chips and len(by_chip) == len(chips) else 0
        for by_chip in support.values()
    )
    return {
        "declared_chip_denominator": len(chips),
        "minimum_distinct_cells_per_chip": minimum,
        "exact_action_strata_by_minimum_distinct_cell_count": {
            str(depth): count for depth, count in sorted(depths.items())
        },
        "exact_action_strata_meeting_depth_on_every_declared_chip": sum(
            count for depth, count in depths.items() if depth >= minimum
        ),
    }


def same_cell_contrast_depth(entries, chips, contrast, minimum):
    """Count declared cells sharing both frozen write actions within the chip."""
    a, b = contrast
    a_cells, b_cells = set(), set()
    for signature, cell in entries:
        if signature == a:
            a_cells.add(cell)
        elif signature == b:
            b_cells.add(cell)
    overlap = Counter(chip for chip, _ in a_cells & b_cells)
    depths = Counter(overlap[chip] for chip in chips)
    bottleneck = min(depths, default=0)
    return {
        "declared_chip_denominator": len(chips),
        "minimum_paired_cells_per_chip": minimum,
        "chips_by_paired_cell_count": {str(n): count for n, count in sorted(depths.items())},
        "minimum_observed_paired_cells_across_chips": bottleneck,
        "every_chip_meets_minimum": bool(chips) and bottleneck >= minimum,
    }


def same_cell_order_balance(actions, matched_write_index, contrast, minimum):
    """Count exclusive opposite action orders on distinct planned cells."""
    a, b = contrast
    planned_chips = {key[0] for key in actions}
    episodes = defaultdict(lambda: defaultdict(list))
    for key, action in actions.items():
        if action in contrast:
            episodes[key[:3]][action].append(key)

    cell_orders = defaultdict(set)
    episode_status = Counter()
    for episode, by_action in episodes.items():
        a_keys, b_keys = by_action[a], by_action[b]
        if len(a_keys) > 1 or len(b_keys) > 1:
            order = "repeated_planned_action"
        elif not a_keys or not b_keys:
            order = "missing_paired_action_in_episode_plan"
        else:
            ai = matched_write_index.get(a_keys[0])
            bi = matched_write_index.get(b_keys[0])
            if ai is None or bi is None:
                order = "missing_eligible_plan_match"
            else:
                order = "a_before_b" if ai < bi else "b_before_a"
        episode_status[order] += 1
        cell_orders[episode[:2]].add(order)

    directions = ("a_before_b", "b_before_a")
    cell_status = Counter()
    per_chip = defaultdict(Counter)
    for (chip, _), orders in cell_orders.items():
        if set(directions) <= orders:
            status = "mixed_order"
        elif orders == {directions[0]}:
            status = directions[0]
        elif orders == {directions[1]}:
            status = directions[1]
        else:
            status = "unresolved"
        cell_status[status] += 1
        per_chip[chip][status] += 1
    floors = {direction: min((per_chip[chip][direction] for chip in planned_chips), default=0)
              for direction in directions}
    return {
        "declared_chip_denominator": len(planned_chips),
        "minimum_exclusive_cells_per_order_per_chip": minimum,
        "planned_contrast_episodes_by_status": dict(sorted(episode_status.items())),
        "planned_contrast_cells_by_status": dict(sorted(cell_status.items())),
        "minimum_exclusive_cells_across_chips_by_order": floors,
        "every_chip_meets_both_order_minima": bool(planned_chips) and all(
            depth >= minimum for depth in floors.values()),
    }


def _csv_reader(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("input must be a regular file")
    with path.open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds byte limit")
    if b"\x00" in raw:
        raise ValueError("input contains NUL")
    return csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)


def _parse_action(parts):
    protocol, read, write, width = parts
    if (not IDENTIFIER.fullmatch(protocol) or number(read) is None
            or number(write) is None or number(width, positive=True) is None):
        raise ValueError("invalid declared action in frozen roster")
    return protocol, Decimal(read), Decimal(write), Decimal(width)


def _frozen_contrast(path):
    reader = _csv_reader(path)
    header = next(reader, [])
    if len(header) != len(ACTION_FIELDS) or set(header) != set(ACTION_FIELDS):
        raise ValueError("contrast requires exactly its four action columns")
    indices = [header.index(name) for name in ACTION_FIELDS]
    actions = []
    for row in reader:
        if len(actions) == 2 or len(row) != len(ACTION_FIELDS):
            raise ValueError("contrast requires exactly two complete actions")
        actions.append(_parse_action(tuple(row[i] for i in indices)))
    if len(actions) != 2 or actions[0] == actions[1] or actions[0][:2] != actions[1][:2]:
        raise ValueError("contrast requires two different writes with the same protocol and read voltage")
    return tuple(actions)


def _expected_transitions(path, *, bind_actions=False):
    columns = FIELDS[:4] + (ACTION_FIELDS if bind_actions else ())
    reader = _csv_reader(path)
    header = next(reader, [])
    if len(header) != len(columns) or set(header) != set(columns):
        raise ValueError("action roster must have exactly its identity and action columns"
                         if bind_actions else "roster must have the four identity columns exactly once")
    indices = [header.index(name) for name in columns]
    keys = {}
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS or len(row) != len(columns):
            raise ValueError("roster row limit exceeded or wrong field count")
        parts = tuple(row[i] for i in indices)
        key = parts[:4]
        if not all(IDENTIFIER.fullmatch(s) for s in key):
            raise ValueError("invalid roster identity")
        if key in keys:
            raise ValueError("duplicate roster transition identity")
        if bind_actions:
            keys[key] = _parse_action(parts[4:])
        else:
            keys[key] = None
    if not keys:
        raise ValueError("roster must not be empty")
    return keys if bind_actions else set(keys)


def audit(path, *, expected_path=None, expected_actions_path=None,
          diagnose_joint_chip_support=False, minimum_cells_per_chip=None,
          contrast_path=None, minimum_paired_cells_per_chip=None,
          minimum_each_order_per_chip=None):
    """Return redacted counts, rejecting invalid identities and local timelines."""
    if expected_path is not None and expected_actions_path is not None:
        raise ValueError("supply either a transition roster or an action roster, not both")
    if (minimum_cells_per_chip is not None
            and (type(minimum_cells_per_chip) is not int or not 1 <= minimum_cells_per_chip <= MAX_ROWS)):
        raise ValueError(f"minimum cells per chip must be an integer from 1 to {MAX_ROWS}")
    if contrast_path is not None or minimum_paired_cells_per_chip is not None:
        if contrast_path is None or expected_actions_path is None:
            raise ValueError("same-cell contrast requires the contrast CSV and --expected-actions")
        if minimum_paired_cells_per_chip is None:
            minimum_paired_cells_per_chip = 1
        if (type(minimum_paired_cells_per_chip) is not int
                or not 1 <= minimum_paired_cells_per_chip <= MAX_ROWS):
            raise ValueError(f"minimum paired cells per chip must be an integer from 1 to {MAX_ROWS}")
    if minimum_each_order_per_chip is not None and (
            type(minimum_each_order_per_chip) is not int
            or not 1 <= minimum_each_order_per_chip <= MAX_ROWS or contrast_path is None):
        raise ValueError("order balance requires the frozen contrast and a valid per-order floor")
    contrast = _frozen_contrast(contrast_path) if contrast_path is not None else None
    actions = (_expected_transitions(expected_actions_path, bind_actions=True)
               if expected_actions_path is not None else None)
    expected = (set(actions) if actions is not None else
                _expected_transitions(expected_path) if expected_path is not None else None)
    reader = _csv_reader(path)
    header = next(reader, [])
    if len(header) != len(FIELDS) or set(header) != set(FIELDS):
        raise ValueError("input must have the declared columns exactly once")
    transitions = defaultdict(list)
    previous = {}
    seen = set()
    invalid = set()
    count = 0
    for count, row in enumerate(reader, 1):
        if count > MAX_ROWS or len(row) != len(FIELDS):
            raise ValueError("row limit exceeded or CSV record has wrong field count")
        d = dict(zip(header, row))
        key = tuple(d[k] for k in FIELDS[:4])
        if not all(IDENTIFIER.fullmatch(s) for s in key):
            raise ValueError("invalid physical identity or transition label")
        if not INDEX.fullmatch(d["event_index"]):
            raise ValueError("invalid event index")
        episode = key[:3]
        idx = int(d["event_index"])
        old = previous.get(episode)
        if old and idx <= old[0]:
            raise ValueError("event indices must increase within each chip/cell/episode")
        if old and idx > old[0] + 1 and old[1] == key:
            invalid.add(key)
        if key in seen and old and old[1] != key:
            invalid.add(key)
        seen.add(key)
        previous[episode] = (idx, key)
        role = d["kind"]
        v = number(d["voltage_V"])
        if role == "write":
            width = number(d["width_s"], True)
            valid = v is not None and width is not None and d["conductance_S"] == ""
            if valid:
                width = Decimal(d["width_s"])
        else:
            width = None
            valid = role in ("pre_read", "post_read") and v is not None and (
                d["width_s"] == "" and number(d["conductance_S"], True) is not None
            )
        # The binary64 range guard bounds admission. Protocol matching and
        # cross-chip support use the exact declared decimal voltage for both
        # read and write events, even when neighboring decimals round alike.
        if valid:
            v = Decimal(d["voltage_V"])
        protocol = d["protocol"]
        transitions[key].append((role, v, valid and bool(IDENTIFIER.fullmatch(protocol)), protocol, width, idx))
    reasons = Counter()
    eligible = []
    read_coverage, action_coverage = [], []
    expected_read_coverage, expected_action_coverage = [], []
    matched_action_coverage = []
    all_action_cells, expected_action_cells, matched_action_cells = [], [], []
    matched_write_index = {}
    action_mismatches, action_field_mismatches = 0, Counter()
    for key, events in transitions.items():
        if key in invalid:
            reasons["noncontiguous_episode_events"] += 1
        elif tuple(e[0] for e in events) != ROLES:
            reasons["expected_exactly_pre_write_post"] += 1
        elif not all(e[2] for e in events):
            reasons["invalid_event_fields"] += 1
        elif len({e[3] for e in events}) != 1:
            reasons["protocol_mismatch"] += 1
        elif events[0][1] != events[2][1]:
            reasons["read_voltage_mismatch"] += 1
        else:
            eligible.append(key)
            read_signature = (events[0][3], events[0][1])
            action_signature = read_signature + (events[1][1], events[1][4])
            read_coverage.append((read_signature, key[0]))
            action_coverage.append((action_signature, key[0]))
            if minimum_cells_per_chip is not None:
                all_action_cells.append((action_signature, key[:2]))
            if expected is not None and key in expected:
                expected_read_coverage.append((read_signature, key[0]))
                expected_action_coverage.append((action_signature, key[0]))
                if minimum_cells_per_chip is not None:
                    expected_action_cells.append((action_signature, key[:2]))
                if actions is not None:
                    planned = actions[key]
                    if action_signature == planned:
                        if minimum_each_order_per_chip is not None:
                            matched_write_index[key] = events[1][5]
                        matched_action_coverage.append((action_signature, key[0]))
                        if minimum_cells_per_chip is not None or contrast is not None:
                            matched_action_cells.append((action_signature, key[:2]))
                    else:
                        action_mismatches += 1
                        for field, actual, intended in zip(ACTION_FIELDS, action_signature, planned):
                            if actual != intended:
                                action_field_mismatches[field] += 1
    report = {
        "schema": "clotho.rram_write_pair_audit.v1",
        "events": count,
        "declared_transitions": len(transitions),
        "eligible_transitions": len(eligible),
        "rejected_transitions_by_primary_reason": dict(sorted(reasons.items())),
        "eligible_declared_cells": len({k[:2] for k in eligible}),
        "eligible_declared_chips": len({k[0] for k in eligible}),
        "declared_read_condition_coverage": coverage(read_coverage),
        "declared_exact_action_coverage": coverage(action_coverage),
    }
    if expected is not None:
        captured = transitions.keys()
        report["expected_roster"] = {
            "expected_transitions": len(expected),
            "missing_expected_transitions": len(expected - captured),
            "unexpected_captured_transitions": len(captured - expected),
            "present_expected_ineligible_transitions": len((expected & captured) - set(eligible)),
        }
        report["expected_roster_eligible_coverage"] = {
            "eligible_expected_transitions": len(expected_action_coverage),
            "eligible_expected_chips": len({chip for _, chip in expected_action_coverage}),
            "read_condition_coverage": coverage(expected_read_coverage),
            "exact_action_coverage": coverage(expected_action_coverage),
        }
    if actions is not None:
        report["expected_action_plan"] = {
            "matching_structurally_eligible_transitions": len(matched_action_coverage),
            "mismatching_structurally_eligible_transitions": action_mismatches,
            "mismatching_transitions_by_action_field": dict(sorted(action_field_mismatches.items())),
            "matching_exact_action_coverage": coverage(matched_action_coverage),
        }
    if diagnose_joint_chip_support:
        support = {"all_captured_chips": joint_chip_support(action_coverage, {k[0] for k in transitions})}
        if expected is not None:
            support["expected_roster_chips"] = joint_chip_support(
                expected_action_coverage, {k[0] for k in expected}
            )
        if actions is not None:
            support["matching_action_roster_chips"] = joint_chip_support(
                matched_action_coverage, {k[0] for k in actions}
            )
        report["declared_exact_action_joint_chip_support"] = support
    if minimum_cells_per_chip is not None:
        depth = {"all_captured_chips": exact_action_cell_depth(
            all_action_cells, {k[0] for k in transitions}, minimum_cells_per_chip
        )}
        if expected is not None:
            depth["expected_roster_chips"] = exact_action_cell_depth(
                expected_action_cells, {k[0] for k in expected}, minimum_cells_per_chip
            )
        if actions is not None:
            depth["matching_action_roster_chips"] = exact_action_cell_depth(
                matched_action_cells, {k[0] for k in actions}, minimum_cells_per_chip,
                planned_actions=actions.values(),
            )
        report["declared_exact_action_cell_depth"] = depth
    if contrast is not None:
        planned_chips = {key[0] for key in actions}
        report["frozen_same_cell_action_contrast"] = {
            "planned": same_cell_contrast_depth(
                ((action, key[:2]) for key, action in actions.items()),
                planned_chips, contrast, minimum_paired_cells_per_chip,
            ),
            "eligible_and_plan_matched": same_cell_contrast_depth(
                matched_action_cells, planned_chips, contrast, minimum_paired_cells_per_chip,
            ),
        }
    if minimum_each_order_per_chip is not None:
        report["frozen_same_cell_order_balance"] = same_cell_order_balance(
            actions, matched_write_index, contrast, minimum_each_order_per_chip,
        )
    return report


def _minimum_arg(raw):
    if len(raw) > len(str(MAX_ROWS)) or not INDEX.fullmatch(raw):
        raise argparse.ArgumentTypeError(f"must be an integer from 1 to {MAX_ROWS}")
    parsed = int(raw)
    if not 1 <= parsed <= MAX_ROWS:
        raise argparse.ArgumentTypeError(f"must be an integer from 1 to {MAX_ROWS}")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--require-shared-action", action="store_true",
                        help="also require a declared exact action shared across chip labels")
    roster = parser.add_mutually_exclusive_group()
    roster.add_argument("--expected-transitions", type=Path,
                        help="identity-only CSV roster; require exact captured transition coverage")
    roster.add_argument("--expected-actions", type=Path,
                        help="independent CSV roster; require exact transition identities and actions")
    parser.add_argument("--diagnose-joint-chip-support", action="store_true",
                        help="count exact actions supported across every captured or frozen chip")
    parser.add_argument("--require-action-cells-per-chip", type=_minimum_arg,
                        help="require one exact action on at least N distinct declared cells per chip; "
                             "use only eligible roster-matched transitions when a roster is supplied")
    parser.add_argument("--require-same-cell-action-contrast", type=Path,
                        help="frozen two-action contrast CSV; requires --expected-actions")
    parser.add_argument("--minimum-paired-cells-per-chip", type=_minimum_arg,
                        help="paired-cell floor for every planned chip (default: 1)")
    parser.add_argument("--minimum-each-order-per-chip", type=_minimum_arg,
                        help="require distinct exclusive A→B and B→A cells per chip, "
                             "using the two contrast rows in CSV order")
    args = parser.parse_args()
    try:
        report = audit(args.csv, expected_path=args.expected_transitions,
                       expected_actions_path=args.expected_actions,
                       diagnose_joint_chip_support=args.diagnose_joint_chip_support,
                       minimum_cells_per_chip=args.require_action_cells_per_chip,
                       contrast_path=args.require_same_cell_action_contrast,
                       minimum_paired_cells_per_chip=args.minimum_paired_cells_per_chip,
                       minimum_each_order_per_chip=args.minimum_each_order_per_chip)
    except (OSError, UnicodeError, csv.Error):
        parser.exit(2, "error: input could not be read as UTF-8 CSV\n")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if (not report["eligible_transitions"]
            or report["eligible_transitions"] != report["declared_transitions"]):
        return 1
    roster = report.get("expected_roster")
    if roster is not None and (roster["missing_expected_transitions"] or roster["unexpected_captured_transitions"]):
        return 1
    action_plan = report.get("expected_action_plan")
    if action_plan is not None and action_plan["mismatching_structurally_eligible_transitions"]:
        return 1
    gate = (action_plan["matching_exact_action_coverage"] if action_plan is not None
            else report["declared_exact_action_coverage"])
    if args.require_shared_action and not gate["multi_chip_strata"]:
        return 1
    depth = report.get("declared_exact_action_cell_depth")
    if depth is not None:
        cohort = ("matching_action_roster_chips" if args.expected_actions is not None
                  else "expected_roster_chips" if args.expected_transitions is not None
                  else "all_captured_chips")
        if not depth[cohort]["exact_action_strata_meeting_depth_on_every_declared_chip"]:
            return 1
    contrast = report.get("frozen_same_cell_action_contrast")
    if contrast is not None and not contrast["eligible_and_plan_matched"]["every_chip_meets_minimum"]:
        return 1
    order = report.get("frozen_same_cell_order_balance")
    if order is not None and not order["every_chip_meets_both_order_minima"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
