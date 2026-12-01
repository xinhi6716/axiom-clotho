"""Count exact joint and one-axis recipe support from fit metadata only."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import stat

from preflight_rram_split_read_pairing import INDEX, MAX_BYTES, MAX_ROWS, TOKEN


STATUS = ("joint_supported", "marginal_only", "marginal_unsupported")
UNRESOLVED = {"unknown", "unreported", "not_reported"}


def read_roster(path, axes):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("recipe roster must be a regular file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("recipe roster exceeds byte limit")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(rows, []) != ["unit", *axes]:
        raise ValueError("recipe roster must have exactly unit and the declared axes, in order")
    roster = {}
    for i, row in enumerate(rows, 1):
        if i > MAX_ROWS or len(row) != len(axes) + 1:
            raise ValueError("recipe roster exceeds row limit or has wrong field count")
        if any(not TOKEN.fullmatch(value) or value.casefold() in UNRESOLVED for value in row):
            raise ValueError("recipe roster requires resolved unit and axis labels")
        if row[0] in roster:
            raise ValueError("recipe roster repeats a declared unit")
        roster[row[0]] = tuple(row[1:])
    if not roster:
        raise ValueError("recipe roster is empty")
    return (info.st_dev, info.st_ino), sha256(raw).hexdigest(), roster


def summarize(fit, evaluation, axes, minimum):
    """Compare validated disjoint one-recipe-per-unit rosters."""
    fit_counts = Counter(fit.values())
    marginals = [Counter() for _ in axes]
    for recipe, count in fit_counts.items():
        for axis, value in zip(marginals, recipe):
            axis[value] += count
    evaluation_counts = Counter(evaluation.values())
    recipes = dict.fromkeys(STATUS, 0)
    units = dict.fromkeys(STATUS, 0)
    axis_below = dict.fromkeys(axes, 0)
    joint_histogram = Counter()
    for recipe, count in evaluation_counts.items():
        joint = fit_counts[recipe]
        joint_histogram[joint] += 1
        below = [name for name, axis, value in zip(axes, marginals, recipe)
                 if axis[value] < minimum]
        for name in below:
            axis_below[name] += count
        status = STATUS[0] if joint >= minimum else STATUS[2] if below else STATUS[1]
        recipes[status] += 1
        units[status] += count
    return {
        "schema": "clotho.rram_recipe_support.v1",
        "support_semantics": "exact_declared_recipe_tokens_in_fit_roster",
        "ordered_axes": list(axes),
        "minimum_distinct_fit_units": minimum,
        "fit_units": len(fit),
        "fit_distinct_recipes": len(fit_counts),
        "attempted_evaluation_units": len(evaluation),
        "attempted_evaluation_distinct_recipes": len(evaluation_counts),
        "evaluation_units_by_status": units,
        "evaluation_distinct_recipes_by_status": recipes,
        "evaluation_distinct_recipes_by_joint_fit_unit_count": dict(sorted(joint_histogram.items())),
        "evaluation_units_below_marginal_minimum_by_axis": axis_below,
        "all_attempted_evaluation_units_joint_supported": units[STATUS[0]] == len(evaluation),
        "physical_genealogy_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-roster", type=Path, required=True)
    parser.add_argument("--evaluation-roster", type=Path, required=True)
    parser.add_argument("--axes", nargs="+", required=True)
    parser.add_argument("--minimum-fit-units", default="1")
    parser.add_argument("--require-joint-support", action="store_true")
    args = parser.parse_args()
    try:
        axes = args.axes
        if (not 2 <= len(axes) <= 12 or len(set(axes)) != len(axes)
                or any(not TOKEN.fullmatch(name) or name == "unit" for name in axes)):
            raise ValueError("declare 2–12 unique recipe axes, excluding unit")
        if not INDEX.fullmatch(args.minimum_fit_units) or not 1 <= int(args.minimum_fit_units) <= MAX_ROWS:
            raise ValueError("minimum fit units must be an integer from 1 to the row limit")
        minimum = int(args.minimum_fit_units)
        fit_file, fit_hash, fit = read_roster(args.fit_roster, axes)
        evaluation_file, evaluation_hash, evaluation = read_roster(args.evaluation_roster, axes)
        if fit_file == evaluation_file or not fit.keys().isdisjoint(evaluation):
            raise ValueError("fit and evaluation require disjoint declared units and distinct roster files")
        report = summarize(fit, evaluation, axes, minimum)
        report["roster_sha256"] = {"fit": fit_hash, "evaluation": evaluation_hash}
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc) if isinstance(exc, ValueError) else "could not read recipe metadata")
    print(json.dumps(report, sort_keys=True))
    return int(args.require_joint_support and not report["all_attempted_evaluation_units_joint_supported"])


if __name__ == "__main__":
    raise SystemExit(main())
