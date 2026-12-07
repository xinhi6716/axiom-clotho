#!/usr/bin/env python3
"""Replay exact saved Ridge arithmetic on pinned query bytes without refitting.

A report with an internally consistent digest can still claim wrong numbers.
Claims are compared coordinate by coordinate; a mismatch never requires
materializing the full recomputed prediction table.
Replay validates every supplied query row, but evaluates the saved weights only
for claimed rows. Unreported owners remain missing in the frozen denominator.
To verify the entire frozen denominator against actual query files, also
supply one --query PATH SHA256 per frozen input shard, including shards with
no report. Query-only validation does not evaluate any missing prediction.
To check owner-to-feature assignment against independently pinned source CSVs,
pass --source-csv QUERY_SHA256 PATH CSV_SHA256 for every frozen shard and
--query for every frozen query. Source CSVs must have the exact artifact
feature headers. The default identity is device_id and the default encoding
is UTF-8; --source-csv-layout can explicitly override either for a shard.
Verification compares by exact device ID and numeric value. To also require
identical decoded CSV feature text in each query, use --require-source-feature-spelling.
It ignores source record order unless --require-source-record-order
is set, which checks compiler order fidelity, not physical chronology.
With --require-compiler-query-bytes, compile each pinned CSV again and
require the canonical output digest to match the frozen query digest.
With --require-compiler-replayable, additionally check the compiler's
optional full-shard arithmetic and output byte budget, including missing
rows. Use --require-complete-merged-receipt to additionally check whether
the downstream receipt for the entire frozen cohort would fit. Individually
replayable shards may not fit together. With --require-any-merged-receipt,
also bound every possible partial receipt: missing owner IDs can consume
more bytes than their numerical curves. At the size limit, an exact bounded
check accounts for changes in the lengths of the numeric receipt fields.
This never counts delivery.
Byte verification alone covers compiler input limits and representation, not prediction
arithmetic for undelivered rows.
Source validation is bounded by
the frozen shard length; only nonzero-coefficient terms on delivered rows consume the dot-product work
budget. Supported intercept-only coordinates are still compared. The full frozen coordinate count is
bounded separately, including null cells. This is a
preflight on declared source bytes, not proof of physical identity or support in training.
Per-shard sources cannot prove the denominator is complete: dropping both
a shard and its source leaves no trace in the supplied plan. To require exact
cohort membership, pass --eligible-roster PATH SHA256 for an independently
pinned JSON object {"device_ids":[...]} containing the whole eligible cohort
and --query for every frozen shard. This checks declared membership, not the
eligibility rule or physical identities. These preflights gate emission
without changing the existing delivery receipt schema.
CLI receipts fit the pinned delivery-coverage reader, or are not emitted.
This does not prove who produced the report, training validity, or generalization.
Exit 0 means complete, 1 means consistent but incomplete, and 2 means invalid.
"""
import argparse
import csv
from fractions import Fraction
import io
import json
from hashlib import sha256
import sys
from pathlib import Path

if __package__:
    from .merge_saved_curve_prediction_shards import MAX_BYTES, MAX_CELLS, MAX_DEVICES, MAX_REPLAY_WORK, MAX_SHARDS, SOURCE, merge, read_roster, serialize_receipt, verify_aggregate_replay_budget, verify_query_roster
    from .prepare_portable_ridge_queries import compile_queries
    from .predict_curve_from_saved_ridge import IDENT, PIN, exact, fields, items, match, pinned, predict_saved, query_number, read_artifact, read_bounded
else:
    from merge_saved_curve_prediction_shards import MAX_BYTES, MAX_CELLS, MAX_DEVICES, MAX_REPLAY_WORK, MAX_SHARDS, SOURCE, merge, read_roster, serialize_receipt, verify_aggregate_replay_budget, verify_query_roster
    from prepare_portable_ridge_queries import compile_queries
    from predict_curve_from_saved_ridge import IDENT, PIN, exact, fields, items, match, pinned, predict_saved, query_number, read_artifact, read_bounded


REPLAY_SCOPE = "PORTABLE_MASKED_RIDGE_EXACT_SHARD_REPLAY_NO_REFIT"
FIXED_WIDTH_PIN = "0" * 64  # For byte sizing only; never emitted as evidence.


def verify(plan, artifact, inputs):
    """Consume (query pin, parsed query, report pin, parsed report) tuples."""
    shards, owners = read_roster(plan)
    names, scales, models = read_artifact(artifact)
    if len(owners) * len(models) > MAX_CELLS:
        raise ValueError("frozen roster coordinate limit exceeded")
    sparse_models = [
        None if model is None else
        (model[0], tuple((j, weight) for j, weight in enumerate(model[1]) if weight))
        for model in models
    ]
    terms_per_row = sum(len(model[1]) for model in sparse_models if model is not None)
    used_features = sorted({j for model in sparse_models if model is not None for j, _ in model[1]})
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
                actual[k] = tuple(map(query_number, items(row["x"], len(names), len(names))))
            fields(report, {"scope", "artifact_sha256", "queries_sha256", "grid", "curves"})
            if report["queries_sha256"] != query_pin:
                raise ValueError("report does not cite supplied frozen query SHA-256")
            if report["scope"] != SOURCE or report["artifact_sha256"] != plan["artifact_sha256"]:
                raise ValueError("prediction scope or artifact SHA-256 does not match roster")
            if report["grid"] != artifact["grid"]:
                raise ValueError("prediction grid does not match saved artifact")
            claimed_rows = items(report["curves"], 1, len(ids))
            selected = set()
            for claimed in claimed_rows:
                fields(claimed, {"device_id", "curve"})
                key = claimed["device_id"]
                if type(key) is not str or key not in actual:
                    raise ValueError("prediction ID is not in replayed query shard")
                if key in selected:
                    raise ValueError("duplicate prediction ID")
                selected.add(key)
            work += len(selected) * terms_per_row
            if work > MAX_REPLAY_WORK:
                raise ValueError("aggregate replay work limit exceeded")
            # Re-evaluate exactly what's claimed. An unreported row may have
            # been omitted because the arithmetic exceeds the runtime budget;
            # it is not evidence against distinct rows that were delivered.
            for claimed in claimed_rows:
                key = claimed["device_id"]
                vals = items(claimed["curve"], len(models), len(models))
                xs = {j: actual[key][j] / scales[j] for j in used_features}
                for i, (got, model) in enumerate(zip(vals, sparse_models, strict=True)):
                    if model is None:
                        want = None
                    else:
                        intercept, weights = model
                        total = Fraction(0)
                        # Zero adds cannot change a previously checked sum.
                        # Preserve nonzero term order and every intermediate check.
                        for j, weight in weights:
                            total = exact(total + xs[j] * weight)
                        want = str(exact(intercept + total))
                    if got != want:
                        raise ValueError(f"exact prediction mismatch for {key!r} at coordinate {i}")
            # Existing reconciliation separately verifies scope, artifact digest,
            # grid, canonical encodings, null mask, and unique report owners.
            yield report_pin, report

    result = merge(plan, artifact, replay())
    result["scope"] = REPLAY_SCOPE
    result["replayed_shards"] = len(seen)
    return result


def complete_receipt_scaffold_bytes(plan, artifact):
    """Count complete receipt framing, with a two-byte empty list per curve."""
    scaffold = merge(plan, artifact, ())
    scaffold.update(scope=REPLAY_SCOPE, status="COMPLETE", roster_sha256=FIXED_WIDTH_PIN,
                    received_devices=scaffold["expected_devices"], replayed_shards=len(scaffold["shards"]))
    for row in scaffold["curves"]:
        row.update(status="PREDICTED", curve=[])
    for shard in scaffold["shards"]:
        shard.update(report_sha256=FIXED_WIDTH_PIN, missing_device_ids=[])
    return len(serialize_receipt(scaffold))


def shard_partial_options(curves):
    """Return best growth and non-dominated near-optimal loss/empty/missing states."""
    # In a missing row the status grows by 9 bytes and the curve becomes
    # four-byte null. Its ASCII identifier is added to the shard's missing
    # list (two quotes plus one comma except the first).
    drops = sorted((len(device_id) + 16 - size for device_id, size in curves),
                   reverse=True)
    growth, running = [0], 0
    for k, delta in enumerate(drops, 1):
        running += delta
        # Emptying a shard also replaces the 66-byte quoted report pin with null.
        growth.append(running - 1 - (62 if k == len(drops) else 0))
    best = max(growth)
    options = {}
    for k, v in enumerate(growth):
        loss = best-v
        if loss <= 4:
            # Fewer missing owners means no more header digit shrinkage.
            options.setdefault((loss, int(k == len(drops))), k)
    return best, options


def exact_partial_growth(shards, owner_count):
    """Worst serialized growth vs COMPLETE, including both decimal field widths."""
    upper = sum(best for best, _ in shards)
    if upper <= 4:
        return 0
    states = {(0, 0): 0}  # (loss vs shard maxima, emptied shards) -> fewest missing
    for _, options in shards:
        combined = {}
        for (loss, empty), missing in states.items():
            for (added_loss, added_empty), added_missing in options.items():
                total_loss = loss+added_loss
                if total_loss <= 4:
                    key = (total_loss, empty+added_empty)
                    n = missing+added_missing
                    combined[key] = min(n, combined.get(key, n))
        states = combined
    # A state with >4 loss cannot beat the maximum shard growth state:
    # at most 3 digits of owner count and 1 digit of shard count are lost.
    shard_count = len(shards)
    full_width = len(str(owner_count))+len(str(shard_count))
    return max(0, *(upper-loss-4-full_width+len(str(owner_count-missing))
                    +len(str(shard_count-empty))
                    for (loss, empty), missing in states.items() if missing))


def verify_query_sources(plan, artifact, queries, sources, *, source_layouts=(),
                         require_source_record_order=False, require_source_feature_spelling=False,
                         require_compiler_query_bytes=False, require_compiler_replayable=False,
                         require_complete_merged_receipt=False, require_any_merged_receipt=False):
    """Validate every declared exact owner/vector against separately pinned CSV bytes."""
    shards, _ = read_roster(plan)
    by_query = {}
    for pin, path, source_pin in sources:
        if pin not in shards or pin in by_query or not match(source_pin, PIN):
            raise ValueError("unexpected or duplicate source binding, or invalid CSV SHA-256")
        by_query[pin] = path, source_pin
    if by_query.keys() != shards.keys():
        raise ValueError("source verification requires a CSV for every frozen query shard")

    size_preflight = require_complete_merged_receipt or require_any_merged_receipt
    full_preflight = require_compiler_replayable or size_preflight
    if full_preflight:
        verify_aggregate_replay_budget(plan, artifact)
    merged_bytes = (complete_receipt_scaffold_bytes(plan, artifact)
                    if size_preflight else None)
    partial_options = []
    names, _, _ = read_artifact(artifact)
    layouts = {}
    for pin, identity, encoding in source_layouts:
        if pin not in by_query or pin in layouts:
            raise ValueError("source CSV layout must bind one distinct frozen query")
        if encoding not in ("utf-8", "utf-8-sig"):
            raise ValueError("source CSV encoding must be utf-8 or utf-8-sig")
        layouts[pin] = identity, encoding
    for pin in by_query:
        identity, _ = layouts.get(pin, ("device_id", "utf-8"))
        if not match(identity, IDENT) or identity in names:
            raise ValueError("identity column must be a valid distinct name")

    def vectors(doc, count):
        fields(doc, {"features", "rows"})
        if doc["features"] != names:
            raise ValueError("query feature order or identity does not match artifact")
        result = {}
        for row in items(doc["rows"], count, count):
            fields(row, {"device_id", "x"})
            key = row["device_id"]
            if type(key) is not str or key in result:
                raise ValueError("invalid or duplicate query device ID")
            values = items(row["x"], len(names), len(names))
            result[key] = (tuple(map(query_number, values)),
                           tuple(values) if require_source_feature_spelling else None)
        return result

    def compare_source(raw, expected, identity, encoding):
        headers = {identity, *names}
        with io.StringIO(raw.decode(encoding), newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, None)
            if header is None or len(header) != len(headers) or set(header) != headers:
                raise ValueError("CSV requires exactly one identity and each exact model feature header")
            key_index = header.index(identity)
            feature_indices = [header.index(name) for name in names]
            remaining = set(expected)
            query_order = iter(expected) if require_source_record_order else None
            for record in rows:
                if len(record) != len(header):
                    raise ValueError("source CSV has invalid record width")
                key = record[key_index]
                values = tuple(record[i] for i in feature_indices)
                if key not in remaining or tuple(map(query_number, values)) != expected[key][0]:
                    raise ValueError("query owner/feature assignment differs from pinned source CSV")
                if require_source_feature_spelling and values != expected[key][1]:
                    raise ValueError("query feature spelling differs from pinned source CSV")
                if query_order is not None and key != next(query_order):
                    raise ValueError("query record order differs from pinned source CSV")
                remaining.remove(key)
            if remaining:
                raise ValueError("query owner/feature assignment differs from pinned source CSV")

    def checked():
        nonlocal merged_bytes
        for pin, doc in queries:
            if pin not in by_query:
                raise ValueError("unexpected frozen query shard for source verification")
            path, source_pin = by_query[pin]
            raw = read_bounded(Path(path))
            if sha256(raw).hexdigest() != source_pin:
                raise ValueError("source CSV does not match independently pinned SHA-256")
            identity, encoding = layouts.get(pin, ("device_id", "utf-8"))
            if require_compiler_query_bytes or full_preflight:
                rebuilt = compile_queries(artifact, raw, identity, allow_utf8_bom=encoding == "utf-8-sig")
                # serialize_receipt uses the compiler's canonical compact
                # ASCII JSON, sorted keys, final LF and input byte budget.
                # The CLI pin proves which bytes were parsed into doc; check
                # object equality as well for this callable's other users.
                if sha256(serialize_receipt(rebuilt)).hexdigest() != pin or rebuilt != doc:
                    raise ValueError("frozen query bytes differ from canonical compiler output")
            else:
                compare_source(raw, vectors(doc, len(shards[pin])), identity, encoding)
            yield pin, doc
            if full_preflight:
                # The roster consumer has now validated this shard's unique
                # pin, owners and dimensions, so the aggregate cap applies.
                prediction = predict_saved(artifact, rebuilt, receipt_pins={
                    "artifact_sha256": plan["artifact_sha256"], "queries_sha256": pin,
                })
                if merged_bytes is not None:
                    # Only the curve arrays vary from the scaffold. Their
                    # compact ASCII lengths are additive irrespective of
                    # owner order. Keep at most one shard's values in memory.
                    lengths = []
                    for row in prediction["curves"]:
                        size = len(json.dumps(row["curve"], separators=(",", ":"), ensure_ascii=True))
                        merged_bytes += size-2
                        if merged_bytes > MAX_BYTES:
                            raise ValueError("complete merged replay receipt exceeds downstream pinned byte limit")
                        if require_any_merged_receipt:
                            lengths.append((row["device_id"], size))
                    if require_any_merged_receipt:
                        partial_options.append(shard_partial_options(lengths))
                del prediction

    verify_query_roster(plan, artifact, checked())
    # HOLD saves four bytes relative to COMPLETE. The two decimal header
    # counts can only shrink (up to 3 + 1 bytes under the roster caps).
    if require_any_merged_receipt:
        coarse = max(0, sum(best for best, _ in partial_options)-4)
        if merged_bytes+coarse > MAX_BYTES:
            exact = exact_partial_growth(partial_options, sum(map(len, shards.values())))
            if merged_bytes+exact > MAX_BYTES:
                raise ValueError("cannot certify every partial merged replay receipt within pinned byte limit")


def verify_eligible_roster(plan, eligible):
    """Require equality with the independent cohort, not a subset match."""
    _, owners = read_roster(plan)
    fields(eligible, {"device_ids"})
    ids = set()
    for device in items(eligible["device_ids"], 1, MAX_DEVICES):
        if not match(device, IDENT) or device in ids:
            raise ValueError("invalid or duplicate ID in independently pinned eligible roster")
        ids.add(device)
    if ids != owners.keys():
        raise ValueError("frozen shard roster differs from independently pinned eligible cohort")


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
    parser.add_argument("--source-csv", nargs=3, action="append", default=[],
                        metavar=("QUERY_SHA256", "CSV", "CSV_SHA256"),
                        help="Compare each complete frozen query shard with its independently pinned source.")
    parser.add_argument("--source-csv-layout", nargs=3, action="append", default=[],
                        metavar=("QUERY_SHA256", "IDENTITY_HEADER", "ENCODING"),
                        help="Override the exact identity header and UTF-8 decoder for one frozen "
                             "source; use utf-8-sig only to allow one file-leading BOM.")
    parser.add_argument("--require-source-record-order", action="store_true",
                        help="Check compiler record order against each independently pinned CSV.")
    parser.add_argument("--require-source-feature-spelling", action="store_true",
                        help="Check decoded original CSV feature text, including numeric spelling.")
    parser.add_argument("--require-compiler-query-bytes", action="store_true",
                        help="Rebuild each pinned CSV using the compiler and check the exact query digest.")
    parser.add_argument("--require-compiler-replayable", action="store_true",
                        help="Rebuild canonical query bytes and preflight full-shard prediction "
                             "arithmetic and receipt size without counting any delivery.")
    parser.add_argument("--require-complete-merged-receipt", action="store_true",
                        help="Require full compiler replayability and check the exact downstream "
                             "byte budget for the entire frozen cohort without counting delivery.")
    parser.add_argument("--require-any-merged-receipt", action="store_true",
                        help="Require full compiler replayability and exactly check "
                             "complete and partial merged receipt sizes without counting delivery.")
    parser.add_argument("--eligible-roster", nargs=2,
                        metavar=("ROSTER", "SHA256"),
                        help="Compare the complete frozen denominator with an independently pinned cohort.")
    a = parser.parse_args(argv)
    try:
        if len(a.shard) > MAX_SHARDS:
            raise ValueError("shard replay limit exceeded")
        if max(len(a.query), len(a.source_csv), len(a.source_csv_layout)) > MAX_SHARDS:
            raise ValueError("query roster verification shard limit exceeded")
        plan = pinned(a.roster, a.expected_roster_sha256)
        read_roster(plan)
        artifact = pinned(a.artifact, plan["artifact_sha256"])
        if a.eligible_roster is not None:
            if not a.query:
                raise ValueError("eligible roster verification requires --query for every frozen shard")
            path, pin = a.eligible_roster
            verify_eligible_roster(plan, pinned(Path(path), pin))
        if a.source_csv_layout and not a.source_csv:
            raise ValueError("source CSV layouts require --source-csv")
        if a.require_source_record_order and not a.source_csv:
            raise ValueError("source record-order verification requires --source-csv")
        if a.require_source_feature_spelling and not a.source_csv:
            raise ValueError("source feature-spelling verification requires --source-csv")
        if a.require_compiler_query_bytes and not a.source_csv:
            raise ValueError("compiler query-byte verification requires --source-csv")
        if a.require_compiler_replayable and not a.source_csv:
            raise ValueError("compiler replayability verification requires --source-csv")
        if a.require_complete_merged_receipt and not a.source_csv:
            raise ValueError("complete merged receipt preflight requires --source-csv")
        if a.require_any_merged_receipt and not a.source_csv:
            raise ValueError("complete and partial receipt preflight requires --source-csv")
        query_inputs = ((pin, pinned(Path(path), pin)) for path, pin in a.query)
        if a.source_csv:
            if not a.query:
                raise ValueError("source verification requires --query for every frozen query shard")
            verify_query_sources(plan, artifact, query_inputs, a.source_csv,
                                 source_layouts=a.source_csv_layout,
                                 require_source_record_order=a.require_source_record_order,
                                 require_source_feature_spelling=a.require_source_feature_spelling,
                                 require_compiler_query_bytes=a.require_compiler_query_bytes,
                                 require_compiler_replayable=a.require_compiler_replayable,
                                 require_complete_merged_receipt=a.require_complete_merged_receipt,
                                 require_any_merged_receipt=a.require_any_merged_receipt)
        elif a.query:
            verify_query_roster(plan, artifact, query_inputs)

        def inputs():
            for query_path, query_pin, report_path, report_pin in a.shard:
                yield query_pin, pinned(Path(query_path), query_pin), report_pin, pinned(
                    Path(report_path), report_pin
                )

        result = verify(plan, artifact, inputs())
        result["roster_sha256"] = a.expected_roster_sha256
        serialized = serialize_receipt(result)
    except (OSError, ValueError, ArithmeticError, RecursionError, csv.Error) as exc:
        parser.exit(2, f"saved Ridge shard replay unavailable: {exc}\n")
    sys.stdout.buffer.write(serialized)
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
