#!/usr/bin/env python3
"""Compile a pinned, feature-only lab CSV into portable Ridge query JSON.

Headers are exact, case-sensitive names. Supply one identity column (default
device_id) and exactly the artifact's features, in any column order. Preserve
CSV record order, IDs, and exact numeric text; never infer, trim, fill, or fit.
Excel-style UTF-8 with a file-leading BOM requires --allow-utf8-bom; the
original bytes (including the BOM) remain covered by the CSV pin.
Use --output to publish a query file atomically to a new path without
overwriting a previous batch. Without it, emit query JSON on stdout; shell
redirection can truncate an existing file before this program checks the pins.
Pin the resulting query file separately for prediction. Use
--require-replayable before freezing a batch to run the exact saved predictor
without retaining a prediction receipt. This checks its arithmetic and output
byte budget, not the model's accuracy, observed support, or split independence.
The structural caps match standalone prediction: count every output coordinate
but only nonzero coefficients toward exact dot-product work.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__:
    from .predict_curve_from_saved_ridge import (
        IDENT, MAX_BYTES, MAX_PREDICTION_CELLS, MAX_PREDICTION_WORK, PIN,
        match, pinned, predict_saved, query_number, read_artifact, read_bounded,
    )
else:
    from predict_curve_from_saved_ridge import (
        IDENT, MAX_BYTES, MAX_PREDICTION_CELLS, MAX_PREDICTION_WORK, PIN,
        match, pinned, predict_saved, query_number, read_artifact, read_bounded,
    )


def compile_queries(artifact, raw, id_column="device_id", *, allow_utf8_bom=False):
    names, _, models = read_artifact(artifact)
    if not match(id_column, IDENT) or id_column in names:
        raise ValueError("identity column must be a valid distinct name")
    required = {id_column, *names}
    # Decode at most the initial encoding signature. Header spelling and
    # every subsequent byte-derived field retain their existing exact rules.
    encoding = "utf-8-sig" if allow_utf8_bom else "utf-8"
    with io.StringIO(raw.decode(encoding), newline="") as stream:
        records = csv.reader(stream, strict=True)
        header = next(records, None)
        if header is None or len(header) != len(required) or set(header) != required:
            raise ValueError("CSV requires exactly one identity and each exact model feature header")
        id_index = header.index(id_column)
        indices = [header.index(name) for name in names]
        # Masked and intercept-only coordinates still contribute output cells,
        # but (like any exact zero coefficient) cost no dot-product terms.
        terms_per_row = sum(bool(weight) for model in models if model is not None
                            for weight in model[1])
        maximum = min(2048, MAX_PREDICTION_CELLS // len(models))
        if terms_per_row:
            maximum = min(maximum, MAX_PREDICTION_WORK // terms_per_row)
        rows, seen = [], set()
        for ordinal, record in enumerate(records, start=1):
            if ordinal > maximum:
                raise ValueError("CSV exceeds predictor row or work limit")
            if len(record) != len(header):
                raise ValueError(f"CSV data record {ordinal} has wrong width")
            identity = record[id_index]
            if not match(identity, IDENT) or identity in seen:
                raise ValueError(f"CSV data record {ordinal} has invalid or duplicate identity")
            values = [record[index] for index in indices]
            try:
                for value in values:
                    query_number(value)
            except (ValueError, ArithmeticError) as exc:
                raise ValueError(f"CSV data record {ordinal} has an invalid exact feature") from exc
            seen.add(identity)
            rows.append({"device_id": identity, "x": values})
    if not rows:
        raise ValueError("CSV must contain at least one query record")
    return {"features": names, "rows": rows}


def write_new_output(destination, output):
    """Publish only complete bytes; fail closed if hard links are unavailable."""
    # The temporary file and output are on the same filesystem. A hard link
    # makes the fully written file visible without consuming an existing name,
    # including a destination created concurrently or a dangling symlink.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".clotho-query-",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--expected-artifact-sha256", required=True)
    parser.add_argument("--expected-csv-sha256", required=True)
    parser.add_argument("--id-column", default="device_id")
    parser.add_argument("--allow-utf8-bom", action="store_true",
                        help="accept the optional leading UTF-8 signature without changing raw pinning")
    parser.add_argument("--require-replayable", action="store_true",
                        help="check exact prediction arithmetic and receipt size before publishing")
    parser.add_argument("--output", type=Path, help="publish to a new path; refuse replacement")
    args = parser.parse_args(argv)
    try:
        artifact = pinned(args.artifact, args.expected_artifact_sha256)
        raw = read_bounded(args.csv)
        if (not match(args.expected_csv_sha256, PIN)
                or sha256(raw).hexdigest() != args.expected_csv_sha256):
            raise ValueError("CSV SHA-256 mismatch")
        queries = compile_queries(artifact, raw, args.id_column, allow_utf8_bom=args.allow_utf8_bom)
        output = (json.dumps(queries, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii")
        if len(output) > MAX_BYTES:
            raise ValueError("query JSON exceeds predictor input byte limit")
        if args.require_replayable:
            predict_saved(
                artifact, queries,
                receipt_pins={"artifact_sha256": args.expected_artifact_sha256,
                              "queries_sha256": sha256(output).hexdigest()},
            )
        if args.output is not None:
            write_new_output(args.output, output)
    except (OSError, ValueError, ArithmeticError, RecursionError, csv.Error) as exc:
        parser.exit(2, f"portable Ridge queries unavailable: {exc}\n")
    if args.output is None:
        sys.stdout.buffer.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
