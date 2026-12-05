#!/usr/bin/env python3
"""Audit required-use coverage, not model accuracy, after Ridge shard reconciliation.

Provide the pinned merge or exact shard replay output and an independently frozen required-use plan:
{"roster_sha256": "...", "required": [{"device_id": "01", "grid":
[{"branch": "SET", "voltage": "0"}]}]}.
Every reconciled device must have at least one explicit required coordinate.
Pass --roster to verify the receipt's shard/device membership against the frozen
roster bytes identified by the plan, not only its global coverage counts.
Pass --artifact with --roster to check the same saved artifact bytes pinned
by that roster, including the ordered grid and aligned support mask. This
does not replay or authenticate the delivered prediction values.
Use --require-exact-replay with --roster, --artifact, and one --replay-shard
QUERIES QUERY_SHA256 REPORT REPORT_SHA256 per received shard to independently
replay the reported values and reconcile the entire pinned receipt. Missing
predictions are still missing; unreported query files are not verified.
Pin the plan before inspecting predictions. Pins do not authenticate the sender
or certify that the model was run or that its predictions are accurate.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .merge_saved_curve_prediction_shards import MAX_CELLS, MAX_DEVICES, MAX_SHARDS, read_roster
    from .verify_saved_ridge_shard_replay import verify as replay_saved_shards
    from .predict_curve_from_saved_ridge import IDENT, PIN, fields, items, match, pinned, read_artifact, saved_number
else:
    from merge_saved_curve_prediction_shards import MAX_CELLS, MAX_DEVICES, MAX_SHARDS, read_roster
    from verify_saved_ridge_shard_replay import verify as replay_saved_shards
    from predict_curve_from_saved_ridge import IDENT, PIN, fields, items, match, pinned, read_artifact, saved_number

STATES = ("usable", "unsupported_coordinate", "missing_device")
MERGE_SCOPE = "PORTABLE_MASKED_RIDGE_SHARD_RECONCILIATION"
REPLAY_SCOPE = "PORTABLE_MASKED_RIDGE_EXACT_SHARD_REPLAY_NO_REFIT"


def coordinate(item):
    fields(item, {"branch", "voltage"})
    if not match(item["branch"], IDENT):
        raise ValueError("invalid branch")
    return item["branch"], saved_number(item["voltage"])


def read_merge(merge):
    scope = merge.get("scope") if type(merge) is dict else None
    if scope not in (MERGE_SCOPE, REPLAY_SCOPE):
        raise ValueError("unsupported Ridge receipt scope")
    expected = {"scope", "status", "artifact_sha256", "roster_sha256", "grid",
                "expected_devices", "received_devices", "curves", "shards"}
    fields(merge, expected | ({"replayed_shards"} if scope == REPLAY_SCOPE else set()))
    if not all(match(merge[key], PIN) for key in ("artifact_sha256", "roster_sha256")):
        raise ValueError("invalid receipt pins")
    keys = list(map(coordinate, items(merge["grid"], 1, 512)))
    grid = {key: i for i, key in enumerate(keys)}
    if len(grid) != len(keys):
        raise ValueError("duplicate merge coordinate")
    rows = items(merge["curves"], 1, MAX_DEVICES)
    if len(rows) * len(keys) > MAX_CELLS:
        raise ValueError("merge coordinate limit exceeded")
    curves, missing, common = {}, set(), None
    for row in rows:
        fields(row, {"device_id", "curve", "status"})
        key, val = row["device_id"], row["curve"]
        if not match(key, IDENT) or key in curves:
            raise ValueError("invalid or duplicate merge device")
        if row["status"] == "MISSING_PREDICTION" and val is None:
            missing.add(key)
        elif row["status"] == "PREDICTED":
            val = items(val, len(grid), len(grid))
            mask = tuple(x is None for x in val)
            if common is not None and mask != common:
                raise ValueError("merge coordinate support masks disagree")
            common = mask
            for x in val:
                if x is not None:
                    saved_number(x)
        else:
            raise ValueError("merge device status and curve disagree")
        curves[key] = val
    received = len(curves) - len(missing)
    for field, count in (("expected_devices", len(curves)), ("received_devices", received)):
        if type(merge[field]) is not int or merge[field] != count:
            raise ValueError("merge device counts disagree")
    if merge["status"] != ("HOLD" if missing else "COMPLETE"):
        raise ValueError("merge status disagrees with missing devices")
    claimed_missing, queries, reports = set(), set(), set()
    for shard in items(merge["shards"], 1, MAX_SHARDS):
        fields(shard, {"queries_sha256", "report_sha256", "missing_device_ids"})
        query, report = shard["queries_sha256"], shard["report_sha256"]
        if not match(query, PIN) or query in queries:
            raise ValueError("invalid or duplicate query shard pin")
        queries.add(query)
        absent = items(shard["missing_device_ids"], 0, MAX_DEVICES)
        if report is None:
            if not absent:
                raise ValueError("unreported shard has no missing roster rows")
        elif not match(report, PIN) or report in reports:
            raise ValueError("invalid or duplicate report pin")
        else:
            reports.add(report)
        for key in absent:
            if not match(key, IDENT) or key not in missing or key in claimed_missing:
                raise ValueError("invalid shard missing-device reconciliation")
            claimed_missing.add(key)
    if claimed_missing != missing or len(reports) > received or bool(received) != bool(reports):
        raise ValueError("shard status disagrees with merge device roster")
    if scope == REPLAY_SCOPE:
        n = merge["replayed_shards"]
        if type(n) is not int or n != len(reports):
            raise ValueError("replayed shard count disagrees with reported shard pins")
    return grid, curves


def check_frozen_roster(merge, curves, roster):
    shards, owners = read_roster(roster)
    if roster["artifact_sha256"] != merge["artifact_sha256"]:
        raise ValueError("receipt artifact differs from frozen roster")
    if set(curves) != owners.keys():
        raise ValueError("receipt device IDs differ from frozen roster")
    receipt_shards = {shard["queries_sha256"]: shard for shard in merge["shards"]}
    if receipt_shards.keys() != shards.keys():
        raise ValueError("receipt query shard pins differ from frozen roster")
    for query, members in shards.items():
        shard = receipt_shards[query]
        absent = {key for key in members if curves[key] is None}
        if absent != set(shard["missing_device_ids"]):
            raise ValueError("receipt missing devices disagree with frozen shard membership")
        if (shard["report_sha256"] is not None) != bool(members - absent):
            raise ValueError("receipt report presence disagrees with frozen shard membership")


def check_frozen_artifact(merge, curves, artifact):
    _, _, models = read_artifact(artifact)
    # Match the merge producer's literal ordered-grid contract.
    if merge["grid"] != artifact["grid"]:
        raise ValueError("receipt grid differs from frozen artifact")
    mask = tuple(model is None for model in models)
    if any(tuple(cell is None for cell in row) != mask
           for row in curves.values() if row is not None):
        raise ValueError("receipt support mask differs from frozen artifact")


def check_exact_replay(merge, roster, artifact, replay_shards):
    # The verifier already checks frozen query ownership, exact saved
    # arithmetic, bounds and reconciliation of all reported rows.
    rebuilt = replay_saved_shards(roster, artifact, replay_shards)
    rebuilt["roster_sha256"] = merge["roster_sha256"]
    if merge["scope"] == MERGE_SCOPE:
        del rebuilt["replayed_shards"]
        rebuilt["scope"] = MERGE_SCOPE
    if merge != rebuilt:
        raise ValueError("receipt differs from exact shard replay")


def summarize(counts):
    total = counts.total()
    return {"planned": total, **{k: counts[k] for k in STATES},
            "usable_fraction": str(Fraction(counts["usable"], total))}


def audit(merge, plan, *, roster=None, artifact=None, replay_shards=None):
    """Audit parsed pin-verified documents; all requested cells contribute once."""
    grid, curves = read_merge(merge)
    fields(plan, {"roster_sha256", "required"})
    if plan["roster_sha256"] != merge["roster_sha256"]:
        raise ValueError("required-use plan references a different shard roster")
    if roster is not None:
        check_frozen_roster(merge, curves, roster)
    if artifact is not None:
        if roster is None:
            raise ValueError("frozen artifact requires frozen roster membership")
        check_frozen_artifact(merge, curves, artifact)
    if replay_shards is not None:
        if roster is None or artifact is None:
            raise ValueError("exact replay requires frozen roster and artifact")
        check_exact_replay(merge, roster, artifact, replay_shards)
    by_branch, by_device, seen = defaultdict(Counter), [], set()
    for row in items(plan["required"], len(curves), len(curves)):
        fields(row, {"device_id", "grid"})
        device = row["device_id"]
        if not match(device, IDENT) or device in seen or device not in curves:
            raise ValueError("required-use device missing, foreign or duplicated")
        seen.add(device)
        required = set()
        val = curves[device]
        counts = Counter()
        for entry in items(row["grid"], 1, len(grid)):
            key = coordinate(entry)
            if key not in grid or key in required:
                raise ValueError("unknown or duplicate required coordinate")
            required.add(key)
            state = ("missing_device" if val is None else
                     "unsupported_coordinate" if val[grid[key]] is None else "usable")
            counts[state] += 1
            by_branch[key[0]][state] += 1
        by_device.append({"device_id": device, **summarize(counts)})
    totals = sum(by_branch.values(), Counter())
    fully_usable = sum(x["planned"] == x["usable"] for x in by_device)
    return {"scope": "FROZEN_RIDGE_REQUIRED_USE_COVERAGE_NOT_ACCURACY",
            "status": "COMPLETE" if fully_usable == len(curves) else "HOLD",
            "input_verification_scope": merge["scope"],
            "expected_devices": len(curves), "fully_usable_devices": fully_usable,
            "roster_sha256": merge["roster_sha256"], "coverage": summarize(totals),
            "branches": [{"branch": k, **summarize(c)} for k, c in sorted(by_branch.items())],
            "devices": sorted(by_device, key=lambda row: row["device_id"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("merge", "plan"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--roster", type=Path,
                        help="verify shard membership against this plan-pinned frozen roster")
    parser.add_argument("--artifact", type=Path,
                        help="verify ordered grid and support against roster-pinned artifact")
    parser.add_argument("--require-exact-replay", action="store_true",
                        help="verify the entire receipt against supplied exact shard replays")
    parser.add_argument("--replay-shard", nargs=4, action="append", default=[],
                        metavar=("QUERIES", "QUERY_SHA256", "REPORT", "REPORT_SHA256"))
    args = parser.parse_args(argv)
    if args.replay_shard and not args.require_exact_replay:
        parser.error("--replay-shard requires --require-exact-replay")
    if args.require_exact_replay and (args.roster is None or args.artifact is None):
        parser.error("--require-exact-replay requires --roster and --artifact")
    if args.artifact is not None and args.roster is None:
        parser.error("--artifact requires --roster")
    try:
        merge = pinned(args.merge, args.expected_merge_sha256)
        plan = pinned(args.plan, args.expected_plan_sha256)
        if args.roster is not None:
            fields(plan, {"roster_sha256", "required"})
            roster = pinned(args.roster, plan["roster_sha256"])
            # Explicit JSON null is malformed, not equivalent to omitting --roster.
            fields(roster, {"artifact_sha256", "shards"})
        else:
            roster = None
        artifact = None
        if args.artifact is not None:
            artifact = pinned(args.artifact, roster["artifact_sha256"])
            if artifact is None:
                raise ValueError("expected a saved artifact object")
        if len(args.replay_shard) > MAX_SHARDS:
            raise ValueError("shard replay limit exceeded")
        def replay_inputs():
            for qpath, qpin, rpath, rpin in args.replay_shard:
                yield qpin, pinned(Path(qpath), qpin), rpin, pinned(Path(rpath), rpin)
        result = audit(merge, plan, roster=roster, artifact=artifact,
                       replay_shards=replay_inputs() if args.require_exact_replay else None)
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"Ridge delivery coverage unavailable: {exc}\n")
    result.update(merge_sha256=args.expected_merge_sha256, plan_sha256=args.expected_plan_sha256)
    if args.roster is not None:
        result["frozen_roster_membership_verified"] = True
    if args.artifact is not None:
        result["frozen_artifact_grid_support_verified"] = True
    if args.require_exact_replay:
        result["delivered_values_replayed_no_refit"] = True
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
