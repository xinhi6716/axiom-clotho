#!/usr/bin/env python3
"""Replay exact saved Ridge arithmetic on pinned query bytes without refitting.

A report with an internally consistent digest can still claim wrong numbers.
Replay validates every supplied query row, but evaluates the saved weights only
for claimed rows. Unreported owners remain missing in the frozen denominator.
To verify the entire frozen denominator against actual query files, also
supply one --query PATH SHA256 per frozen input shard, including shards with
no report. Query-only validation does not evaluate any missing prediction.
CLI receipts fit the pinned delivery-coverage reader, or are not emitted.
This does not prove who produced the report, training validity, or generalization.
Exit 0 means complete, 1 means consistent but incomplete, and 2 means invalid.
"""
import argparse
import sys
from pathlib import Path

if __package__:
    from .merge_saved_curve_prediction_shards import MAX_CELLS, MAX_REPLAY_WORK, MAX_SHARDS, merge, read_roster, serialize_receipt, verify_query_roster
    from .predict_curve_from_saved_ridge import fields, items, pinned, predict_saved, query_number, read_artifact
else:
    from merge_saved_curve_prediction_shards import MAX_CELLS, MAX_REPLAY_WORK, MAX_SHARDS, merge, read_roster, serialize_receipt, verify_query_roster
    from predict_curve_from_saved_ridge import fields, items, pinned, predict_saved, query_number, read_artifact


def verify(plan, artifact, inputs):
    """Consume (query pin, parsed query, report pin, parsed report) tuples."""
    shards, owners = read_roster(plan)
    names, _, models = read_artifact(artifact)
    if len(owners) * len(models) > MAX_CELLS:
        raise ValueError("frozen roster coordinate limit exceeded")
    seen = set()

    def replay():
        work = 0
        for query_pin, queries, report_pin, report in inputs:
            if query_pin not in shards or query_pin in seen:
                raise ValueError("unexpected or duplicate frozen query shard")
            seen.add(query_pin)
            fields(queries, {"features", "rows"})
            ids = shards[query_pin]
            rows = items(queries["rows"], len(ids), len(ids))
            if queries["features"] != names:
                raise ValueError("query feature order or identity does not match artifact")
            actual = {}
            for row in rows:
                fields(row, {"device_id", "x"})
                k = row["device_id"]
                if type(k) is not str or k not in ids or k in actual:
                    raise ValueError("query IDs do not match frozen shard owners")
                for value in items(row["x"], len(names), len(names)):
                    query_number(value)
                actual[k] = row
            fields(report, {"scope", "artifact_sha256", "queries_sha256", "grid", "curves"})
            if report["queries_sha256"] != query_pin:
                raise ValueError("report does not cite supplied frozen query SHA-256")
            claimed_rows = items(report["curves"], 1, len(ids))
            selected = {}
            for claimed in claimed_rows:
                fields(claimed, {"device_id", "curve"})
                key = claimed["device_id"]
                if type(key) is not str or key not in actual:
                    raise ValueError("prediction ID is not in replayed query shard")
                if key in selected:
                    raise ValueError("duplicate prediction ID")
                selected[key] = actual[key]
            work += len(selected) * len(models) * len(names)
            if work > MAX_REPLAY_WORK:
                raise ValueError("aggregate replay work limit exceeded")
            # Re-evaluate exactly what's claimed. An unreported row may have
            # been omitted because the arithmetic exceeds the runtime budget;
            # it is not evidence against distinct rows that were delivered.
            subset = {"features": names, "rows": list(selected.values())}
            expected = {r["device_id"]: r["curve"] for r in predict_saved(artifact, subset)["curves"]}
            for claimed in claimed_rows:
                key = claimed["device_id"]
                for i, (got, want) in enumerate(zip(
                    items(claimed["curve"], len(models), len(models)), expected[key], strict=True
                )):
                    if got != want:
                        raise ValueError(f"exact prediction mismatch for {key!r} at coordinate {i}")
            # Existing reconciliation separately verifies scope, artifact digest,
            # grid, canonical encodings, null mask, and unique report owners.
            yield report_pin, report

    result = merge(plan, artifact, replay())
    result["scope"] = "PORTABLE_MASKED_RIDGE_EXACT_SHARD_REPLAY_NO_REFIT"
    result["replayed_shards"] = len(seen)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--expected-roster-sha256", required=True)
    parser.add_argument("--shard", nargs=4, action="append", default=[],
                        metavar=("QUERIES", "QUERY_SHA256", "REPORT", "REPORT_SHA256"),
                        help="Provide the actual pinned query and report files; repeat per available shard.")
    parser.add_argument("--query", nargs=2, action="append", default=[],
                        metavar=("QUERIES", "QUERY_SHA256"),
                        help="Validate the full pinned input roster even with missing predictions; "
                             "supply every frozen query shard when using this option.")
    a = parser.parse_args(argv)
    try:
        if len(a.shard) > MAX_SHARDS:
            raise ValueError("shard replay limit exceeded")
        if len(a.query) > MAX_SHARDS:
            raise ValueError("query roster verification shard limit exceeded")
        plan = pinned(a.roster, a.expected_roster_sha256)
        read_roster(plan)
        artifact = pinned(a.artifact, plan["artifact_sha256"])
        if a.query:
            verify_query_roster(plan, artifact, (
                (pin, pinned(Path(path), pin)) for path, pin in a.query
            ))

        def inputs():
            for query_path, query_pin, report_path, report_pin in a.shard:
                yield query_pin, pinned(Path(query_path), query_pin), report_pin, pinned(
                    Path(report_path), report_pin
                )

        result = verify(plan, artifact, inputs())
        result["roster_sha256"] = a.expected_roster_sha256
        serialized = serialize_receipt(result)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"saved Ridge shard replay unavailable: {exc}\n")
    sys.stdout.buffer.write(serialized)
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
