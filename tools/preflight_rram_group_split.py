"""Audit declared RRAM train/evaluation splits at a chosen physical grouping level."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from itertools import combinations
import re
from pathlib import Path

from preflight_rram_split_read_pairing import INDEX, MAX_ROWS, TOKEN, metadata_csv, roster

UNITS = {"chip": 1, "address": 2, "cell": 3, "episode": 4}


def support(fit, evaluation, unit):
    counts = {}
    for label, depth in UNITS.items():
        train_units = {key[:depth] for key in fit}
        eval_units = {key[:depth] for key in evaluation}
        shared = train_units & eval_units
        counts[label] = {
            "fit_distinct": len(train_units),
            "evaluation_distinct": len(eval_units),
            "shared_declared_units": len(shared),
            "evaluation_rows_on_fit_unit": sum(key[:depth] in shared for key in evaluation),
        }
    return {
        "schema": "clotho.rram_group_split.v1",
        "required_disjoint_unit": unit,
        "support_by_unit": counts,
        "declared_split_disjoint_at_required_unit": not counts[unit]["shared_declared_units"],
        "physical_genealogy_verified": False,
    }


def condition_support(fit, evaluation, unit, minimum):
    depth = UNITS[unit]
    fit_units = defaultdict(set)
    for key, condition in fit.items():
        fit_units[condition].add(key[:depth])
    eval_rows = Counter(evaluation.values())
    histogram = Counter()
    for condition in eval_rows:
        histogram[len(fit_units.get(condition, ()))] += 1
    below = {condition for condition in eval_rows if len(fit_units.get(condition, ())) < minimum}
    return {
        "minimum_distinct_fit_units_per_evaluation_condition": minimum,
        "evaluation_declared_conditions": len(eval_rows),
        "evaluation_conditions_by_distinct_fit_unit_count": dict(sorted(histogram.items())),
        "evaluation_conditions_below_minimum": len(below),
        "evaluation_rows_in_conditions_below_minimum": sum(eval_rows[c] for c in below),
    }


def lot_support(path, fit, evaluation, calibration=None):
    fit_chips = {key[0] for key in fit}
    eval_chips = {key[0] for key in evaluation}
    cal_chips = {key[0] for key in calibration} if calibration is not None else set()
    chips = fit_chips | eval_chips | cal_chips
    lot_by_chip = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != ["chip", "lot"]:
            raise ValueError("lot roster must have exactly chip,lot columns")
        for index, row in enumerate(reader, 1):
            if index > MAX_ROWS or len(row) != 2 or not all(TOKEN.fullmatch(label) for label in row):
                raise ValueError("invalid chip-to-lot declaration")
            chip, lot = row
            if chip in lot_by_chip or chip not in chips or lot.lower() == "unknown":
                raise ValueError("lot roster has a repeated, unexpected, or unknown declaration")
            lot_by_chip[chip] = lot
    if lot_by_chip.keys() != chips:
        raise ValueError("lot roster must cover all declared fit/evaluation chips")
    fit_lots = {lot_by_chip[chip] for chip in fit_chips}
    eval_lots = {lot_by_chip[chip] for chip in eval_chips}
    shared = fit_lots & eval_lots
    result = {"fit_distinct_lots": len(fit_lots), "evaluation_distinct_lots": len(eval_lots),
            "shared_declared_lots": len(shared),
            "evaluation_rows_on_fit_lot": sum(lot_by_chip[key[0]] in shared for key in evaluation)}
    if calibration is not None:
        cal_lots = {lot_by_chip[chip] for chip in cal_chips}
        result.update(calibration_distinct_lots=len(cal_lots),
                      shared_fit_calibration_lots=len(fit_lots & cal_lots),
                      shared_calibration_evaluation_lots=len(cal_lots & eval_lots))
    return result


def checked_wafer_roster(path, chip_ids):
    identity, reader = metadata_csv(path)
    if next(reader, []) != ["chip", "lot", "wafer"]:
        raise ValueError("wafer roster requires exactly chip,lot,wafer")
    by_chip = {}
    unresolved = {"unknown", "unreported", "not_reported"}
    for i, row in enumerate(reader, 1):
        if (i > MAX_ROWS or len(row) != 3
                or any(not TOKEN.fullmatch(label) or label.casefold() in unresolved for label in row)):
            raise ValueError("wafer roster requires bounded resolved chip, lot and wafer identities")
        chip, lot, wafer = row
        if chip in by_chip or chip not in chip_ids:
            raise ValueError("wafer roster repeats a chip or declares an unrostered chip")
        by_chip[chip] = lot, wafer
    if by_chip.keys() != chip_ids:
        raise ValueError("wafer roster must cover every declared chip in every role")
    return identity, by_chip


def wafer_support(roles, by_chip):
    """Count intersections using a wafer identifier scoped by its declared lot."""
    labeled = {role: [by_chip[key[0]] for key in roster] for role, roster in roles.items()}
    by_role = {role: set(rows) for role, rows in labeled.items()}
    pairs = {}
    for left, right in combinations(by_role, 2):
        shared = by_role[left] & by_role[right]
        pairs[left + "_vs_" + right] = {
            "shared_wafer_units": len(shared),
            "right_rows_on_shared_wafers": sum(key in shared for key in labeled[right]),
        }
    return {
        "identity": "declared_lot_and_wafer",
        "declared_wafers_by_role": {role: len(keys) for role, keys in by_role.items()},
        "role_pairs": pairs,
        "all_declared_wafer_roles_disjoint":
            not any(info["shared_wafer_units"] for info in pairs.values()),
    }


def checked_waveform_fingerprints(path, expected):
    """Require one independently declared complete acquisition fingerprint per episode."""
    identity, reader = metadata_csv(path)
    fields = ["chip", "address", "lane", "episode", "waveform_sha256"]
    if next(reader, []) != fields:
        raise ValueError("waveform fingerprints require exactly " + ",".join(fields))
    fingerprints = {}
    for i, row in enumerate(reader, 1):
        if i > MAX_ROWS or len(row) != len(fields):
            raise ValueError("waveform fingerprints exceed row limit or have wrong field count")
        chip, address, lane, episode, digest = row
        if (not TOKEN.fullmatch(chip) or not TOKEN.fullmatch(episode)
                or not INDEX.fullmatch(address) or not INDEX.fullmatch(lane)
                or not re.fullmatch(r"[0-9a-f]{64}", digest, flags=re.ASCII)):
            raise ValueError("waveform fingerprints require resolved keys and lowercase SHA-256")
        key = chip, int(address), int(lane), episode
        if key in fingerprints or key not in expected:
            raise ValueError("waveform fingerprints repeat a key or declare an unrostered episode")
        fingerprints[key] = digest
    if fingerprints.keys() != expected:
        raise ValueError("waveform fingerprints must cover every declared episode in every role")
    return identity, fingerprints


def waveform_alias_support(roles, fingerprints, unit):
    """Close over declared groups and exact saved waveform digest equivalence."""
    depth = UNITS[unit]
    parents = {}
    size = {}
    first_by_digest = {}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for key, digest in fingerprints.items():
        group = key[:depth]
        if group not in parents:
            parents[group] = group
            size[group] = 1
        first = first_by_digest.setdefault(digest, group)
        a, b = root(first), root(group)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parents[b] = a
            size[a] += size[b]

    rows_by_role = {role: Counter(root(key[:depth]) for key in rows)
                    for role, rows in roles.items()}
    direct_by_role = {role: {fingerprints[key] for key in rows} for role, rows in roles.items()}
    role_pairs = {}
    for left, right in combinations(roles, 2):
        shared_components = rows_by_role[left].keys() & rows_by_role[right].keys()
        role_pairs[left + "_vs_" + right] = {
            "direct_shared_waveform_digests": len(direct_by_role[left] & direct_by_role[right]),
            "shared_alias_components": len(shared_components),
            "right_rows_on_shared_alias_components": sum(
                rows_by_role[right][component] for component in shared_components),
        }
    return {
        "declared_episodes_with_fingerprints": len(fingerprints),
        "declared_groups": len(parents),
        "alias_components": sum(key == parent for key, parent in parents.items()),
        "role_pairs": role_pairs,
        "all_alias_components_disjoint": not any(
            pair["shared_alias_components"] for pair in role_pairs.values()),
    }


def calibration_support(fit, calibration, evaluation, unit):
    depth = UNITS[unit]

    def overlap(left, right):
        left_units = {key[:depth] for key in left}
        shared = left_units & {key[:depth] for key in right}
        return {"shared_units": len(shared),
                "right_rows_on_shared_units": sum(key[:depth] in shared for key in right)}

    return {"fit_vs_calibration": overlap(fit, calibration),
            "calibration_vs_evaluation": overlap(calibration, evaluation)}


def held_condition_support(fit, evaluation, calibration):
    eval_conditions = set(evaluation.values())
    in_fit = eval_conditions.intersection(fit.values())
    in_calibration = (eval_conditions.intersection(calibration.values())
                      if calibration is not None else set())
    seen_conditions = in_fit | in_calibration
    return {
        "evaluation_distinct_conditions": len(eval_conditions),
        "evaluation_conditions_seen_in_fit": len(in_fit),
        "evaluation_conditions_seen_in_calibration": len(in_calibration) if calibration is not None else None,
        "evaluation_rows_in_previously_seen_conditions": sum(
            value in seen_conditions for value in evaluation.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Roster format: chip,address,lane,episode,condition. A declared cell is chip/address/lane. "
        "Conditions cannot make a repeated physical grouping independent. "
        "Labels must come from independent acquisition metadata; no genealogy is inferred."
    ))
    parser.add_argument("--fit-roster", type=Path, required=True)
    parser.add_argument("--evaluation-roster", type=Path, required=True)
    parser.add_argument("--disjoint-at", choices=UNITS, required=True)
    condition_mode = parser.add_mutually_exclusive_group()
    condition_mode.add_argument("--minimum-fit-units-per-condition", type=int,
                        help="require this many distinct fit units at the chosen level for each evaluation condition")
    condition_mode.add_argument("--require-held-conditions", action="store_true",
                                help="all evaluation condition labels must be absent from fit and any calibration roster")
    genealogy = parser.add_mutually_exclusive_group()
    genealogy.add_argument("--require-disjoint-lots", type=Path,
                           help="independent chip,lot roster; lot labels must be globally scoped within the cohort")
    genealogy.add_argument("--require-disjoint-wafers", type=Path,
                           help="independent chip,lot,wafer roster; wafer labels are scoped by lot")
    parser.add_argument("--calibration-roster", type=Path,
                        help="third roster; require all three splits to be pairwise disjoint at the declared unit")
    parser.add_argument("--waveform-fingerprints", type=Path,
                        help="complete predeclared episode-to-payload SHA-256 metadata; audit alias closure")
    args = parser.parse_args()
    minimum = args.minimum_fit_units_per_condition
    if minimum is not None and minimum < 1:
        parser.error("minimum fit units per condition must be positive")
    try:
        fit_file, fit = roster(args.fit_roster)
        eval_file, evaluation = roster(args.evaluation_roster)
        report = support(fit, evaluation, args.disjoint_at)
        cal_file, calibration = (roster(args.calibration_roster) if args.calibration_roster is not None
                                 else (None, None))
        if calibration is not None:
            report["declared_calibration_disjointness"] = calibration_support(
                fit, calibration, evaluation, args.disjoint_at)
        if args.require_disjoint_lots is not None:
            report["declared_lot_support"] = lot_support(args.require_disjoint_lots, fit, evaluation, calibration)
        if args.require_disjoint_wafers or args.waveform_fingerprints:
            roles = {"fit": fit}
            if calibration is not None:
                roles["calibration"] = calibration
            roles["evaluation"] = evaluation
        if args.require_disjoint_wafers is not None:
            wafer_file, by_chip = checked_wafer_roster(
                args.require_disjoint_wafers, {key[0] for rows in roles.values() for key in rows})
            role_file_ids = [x for x in (fit_file, cal_file, eval_file, wafer_file) if x is not None]
            if len(role_file_ids) != len(set(role_file_ids)):
                raise ValueError("wafer and role rosters must be distinct input files")
            report["declared_wafer_support"] = wafer_support(roles, by_chip)
        if args.waveform_fingerprints is not None:
            expected = set().union(*(rows.keys() for rows in roles.values()))
            digest_file, fingerprints = checked_waveform_fingerprints(args.waveform_fingerprints, expected)
            file_ids = [x for x in (fit_file, cal_file, eval_file, digest_file) if x is not None]
            if len(file_ids) != len(set(file_ids)):
                raise ValueError("waveform fingerprint and role rosters must be distinct input files")
            report["declared_waveform_alias_support"] = waveform_alias_support(roles, fingerprints, args.disjoint_at)
    except (OSError, UnicodeError, csv.Error):
        parser.exit(2, "error: could not read UTF-8 roster CSV\n")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    failed_support = False
    if minimum is not None:
        fit_support = condition_support(fit, evaluation, args.disjoint_at, minimum)
        report["declared_fit_condition_support"] = fit_support
        failed_support = bool(fit_support["evaluation_conditions_below_minimum"])
    if args.require_held_conditions:
        held = held_condition_support(fit, evaluation, calibration)
        report["declared_held_condition_support"] = held
        failed_support = bool(held["evaluation_rows_in_previously_seen_conditions"])
    print(json.dumps(report, indent=2, sort_keys=True))
    lot_report = report.get("declared_lot_support", {})
    shared_lots = any(lot_report.get(key, 0) for key in (
        "shared_declared_lots", "shared_fit_calibration_lots", "shared_calibration_evaluation_lots"))
    shared_calibration = any(item["shared_units"]
                             for item in report.get("declared_calibration_disjointness", {}).values())
    shared_wafers = not report.get("declared_wafer_support", {}).get(
        "all_declared_wafer_roles_disjoint", True)
    shared_waveforms = not report.get("declared_waveform_alias_support", {}).get(
        "all_alias_components_disjoint", True)
    return int(not report["declared_split_disjoint_at_required_unit"] or failed_support
               or shared_lots or shared_calibration or shared_wafers or shared_waveforms)


if __name__ == "__main__":
    raise SystemExit(main())
