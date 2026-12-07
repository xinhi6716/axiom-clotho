#!/usr/bin/env python3
"""Measure deployment overhead of the native Ridge CLI on synthetic fixtures.

No model or observations leave the temporary directory. The clock measures one
fresh process and its output write, not isolated kernel latency. The comparison
uses identical fit/query inputs and requires byte-equal predictions.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns


ALPHA = "0.5"
SCHEMA = "clotho.ridge_inference.v1"
QUERY_ROWS = 24
TRAIN_MAX = 20_000
FIT_BYTES_MAX = 16_000_000
SUMMARY_BYTES_MAX = 64_000
PREDICTION_BYTES_MAX = 32_000
TIMEOUT_S = 30
FORBIDDEN_FIELDS = {"training_x", "training_y", "training_rows"}
OPT_IN = ("--ridge-inference", "true")


def _features(index):
    # Signed scales and a constant column exercise saved scaling semantics.
    return ((index - 11_000) / 8192, ((index * 177) % 509 - 254) * 1024, 8.0)


def _target(row):
    x, y, _ = row
    return 3 + 5 * x - y / 1024 + (y / 524288) ** 2


def _write_rows(path, header, rows):
    with path.open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _read_bytes(path, limit):
    with path.open("rb") as f:
        payload = f.read(limit + 1)
    if not payload or len(payload) > limit:
        raise ValueError("missing or oversized benchmark output")
    return payload


def _check_summary(node, training_rows, training_targets):
    if isinstance(node, dict):
        if FORBIDDEN_FIELDS.intersection(node):
            raise ValueError("inference artifact contains a training-array field")
        for child in node.values():
            _check_summary(child, training_rows, training_targets)
    elif isinstance(node, list):
        if all(type(x) in (float, int) for x in node):
            numeric = tuple(node)
            if numeric in training_rows or numeric == training_targets:
                raise ValueError("inference artifact reproduces a raw training array")
        else:
            for child in node:
                _check_summary(child, training_rows, training_targets)


def _check_predictions(payload):
    reader = csv.reader(io.StringIO(payload.decode("ascii")), strict=True)
    if next(reader, None) != ["row_index", "prediction"]:
        raise ValueError("unexpected native regression prediction header")
    count = 0
    for i, row in enumerate(reader):
        if len(row) != 2 or row[0] != str(i) or not math.isfinite(float(row[1])):
            raise ValueError("unexpected prediction index or non-finite value")
        count += 1
    if count != QUERY_ROWS:
        raise ValueError("wrong number of held queries")


def _invoke(argv):
    result = subprocess.run(argv, capture_output=True, timeout=TIMEOUT_S, check=False)
    if result.returncode:
        raise ValueError(f"native CLI {argv[1]} failed ({result.returncode})")


def _one_size(binary, directory, count, repeats, invoke=_invoke, clock=perf_counter_ns):
    rows = [_features(i) for i in range(count)]
    targets = tuple(_target(row) for row in rows)
    train, query = directory / "train.csv", directory / "query.csv"
    names = ("process_x", "geometry_y", "constant_k")
    _write_rows(train, (*names, "target"), ((*row, y) for row, y in zip(rows, targets)))
    _write_rows(query, names, (_features(TRAIN_MAX + i) for i in range(QUERY_ROWS)))
    modes = {"legacy": (), "summary": OPT_IN}
    models = {name: directory / (name + ".json") for name in modes}
    for name, args in modes.items():
        invoke([binary, "fit", "--csv", str(train), "--target", "target", "--features",
                ",".join(names), "--model", "ridge", "--alpha", ALPHA, "--out",
                str(models[name]), *args])
    legacy_bytes = _read_bytes(models["legacy"], FIT_BYTES_MAX)
    summary_bytes = _read_bytes(models["summary"], SUMMARY_BYTES_MAX)
    legacy = json.loads(legacy_bytes)
    compact = json.loads(summary_bytes)
    if legacy.get("training_x") != [list(row) for row in rows] or legacy.get("training_y") != list(targets):
        raise ValueError("legacy artifact does not store the expected raw training arrays")
    if (not isinstance(compact, dict) or compact.get("schema_version") != SCHEMA
            or compact.get("model") != "ridge" or compact.get("features") != list(names)
            or compact.get("target") != "target" or not isinstance(compact.get("state"), dict)):
        raise ValueError("unexpected fitted Ridge inference artifact")
    _check_summary(compact, frozenset(rows), targets)
    del legacy, compact, rows, targets
    # All timed forecasts run without any original training file in the fixture.
    train.unlink()
    times = {name: [] for name in modes}
    common = None
    for run in range(repeats):
        # Alternate which mode goes first to reduce order bias.
        order = list(modes) if run % 2 == 0 else list(reversed(modes))
        for name in order:
            path = directory / f"{run}-{name}.csv"
            start = clock()
            invoke([binary, "predict", "--artifact", str(models[name]), "--csv", str(query),
                    "--out", str(path), *modes[name]])
            times[name].append(clock() - start)
            payload = _read_bytes(path, PREDICTION_BYTES_MAX)
            _check_predictions(payload)
            if common is None:
                common = payload
            elif common != payload:
                raise ValueError("native Ridge outputs are not byte-equal")
            path.unlink()
    return {
        "train_rows": count, "held_query_rows": QUERY_ROWS, "repeats_per_mode": repeats,
        "training_csv_deleted_before_predict": True, "predictions_byte_equal": True,
        "prediction_sha256": sha256(common).hexdigest(),
        "artifact_bytes": {"legacy": len(legacy_bytes), "summary": len(summary_bytes)},
        "prediction_process_wall_ns": {
            name: {"median": median(samples), "samples": samples} for name, samples in times.items()
        },
    }


def benchmark(binary, counts=(256, 4096), repeats=5, invoke=_invoke, clock=perf_counter_ns):
    if (not 1 <= len(counts) <= 3 or len(set(counts)) != len(counts)
            or any(type(n) is not int or not 8 <= n <= TRAIN_MAX for n in counts)):
        raise ValueError(f"specify one to three distinct counts in [8, {TRAIN_MAX}]")
    if type(repeats) is not int or not 1 <= repeats <= 9:
        raise ValueError("specify 1 to 9 repetitions")
    cases = []
    for n in counts:
        with TemporaryDirectory(prefix="clotho-ridge-smoke-") as tmp:
            cases.append(_one_size(str(binary), Path(tmp), n, repeats, invoke, clock))
    return {
        "schema_version": "clotho.native_ridge_deployment_benchmark.v1",
        "data": "deterministic synthetic scaled regression; no measured device or accuracy result",
        "timer": "fresh subprocess wall time including launch, inputs and output write; host sample only",
        "alpha": float(ALPHA), "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="locally built native Clotho binary")
    parser.add_argument("--rows", type=int, nargs="+", default=[256, 4096])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    try:
        report = benchmark(args.binary.resolve(strict=True), args.rows, args.repeats)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(2, f"benchmark failed: {exc}\n")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
