#!/usr/bin/env python3
"""Read one explicitly tagged, By Row EasyEXPERT text export without inferring units."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

if __package__:
    from .normalize_iv_csv import measurement_rows, open_measurement_text
else:
    from normalize_iv_csv import measurement_rows, open_measurement_text

TAGS = ("Dimension1", "Dimension2", "Data Name", "Data Unit", "Data Value")
SCHEMA = "clotho/easyexpert-tagged-row/v1"
STRUCTURE_SCHEMA = "clotho/easyexpert-tagged-structure/v1"


def read_export(file, delimiter=","):
    """Return exact field strings, physical source lines and optional declared metadata."""
    reader = csv.reader(file, delimiter=delimiter, strict=True)
    metadata, preamble, samples = {}, [], []
    for row in measurement_rows(reader):
        line = reader.line_num
        if not row or not any(row):
            continue
        tag, *cells = row
        if tag not in TAGS:
            if metadata or samples or any(cell in TAGS for cell in cells):
                raise ValueError(f"line {line}: not a single tagged By Row block")
            preamble.append({"source_line_end": line, "fields": row})
            continue
        if tag == "Data Value":
            if "Data Name" not in metadata:
                raise ValueError(f"line {line}: Data Value requires Data Name first")
            width = len(metadata["Data Name"])
            if len(cells) > width and any(cells[width:]):
                raise ValueError(f"line {line}: data extends past Data Name columns")
            samples.append({"source_line_end": line,
                            "values": cells[:width] + [""] * max(0, width - len(cells))})
            continue
        if samples or tag in metadata:
            raise ValueError(f"line {line}: repeated/late {tag}; sub-results must remain separate")
        metadata[tag] = cells

    if not samples:
        raise ValueError("no Data Value rows found; enable By Row and Tag information")
    names = metadata["Data Name"]
    if not names or any(not name.strip() or name != name.strip() for name in names):
        raise ValueError("Data Name must contain nonempty labels without outer whitespace")
    if len(set(names)) != len(names):
        raise ValueError("Data Name contains duplicate labels")

    def aligned(tag):
        values = metadata.get(tag, [])
        if len(values) > len(names) and any(values[len(names):]):
            raise ValueError(f"{tag}: too many values")
        return [x or None for x in values[:len(names)]] + [None] * max(0, len(names) - len(values))

    def dimensions(tag):
        values = aligned(tag)
        if any(x is not None and not re.fullmatch(r"[1-9][0-9]{0,8}", x) for x in values):
            raise ValueError(f"{tag}: expected positive decimal dimension or blank")
        return [int(x) if x is not None else None for x in values]

    dims2 = dimensions("Dimension2")
    if any(x is not None and x != 1 for x in dims2):
        raise ValueError("multidimensional blocks are not supported; do not guess sweep alignment")
    dims1 = dimensions("Dimension1")
    # By Row indexes each parameter's data vector by row. Padding is blank;
    # a populated value beyond the declared vector has no valid position.
    for ordinal, sample in enumerate(samples, 1):
        for name, size, value in zip(names, dims1, sample["values"]):
            if size is not None and ordinal > size and value.strip():
                raise ValueError(f"line {sample['source_line_end']}: {name!r} has a value at "
                                 f"row {ordinal} beyond declared Dimension1 {size}")
    return {
        "schema": SCHEMA,
        "columns": [dict(name=n, unit=u, dimension1=d, dimension2=e)
                    for n, u, d, e in zip(names, aligned("Data Unit"), dims1, dims2)],
        "preamble": preamble,
        "samples": samples,
    }


def describe_structure(archive, *, include_coverage_runs=False):
    """Summarize channel coverage without serializing any sample or preamble values."""
    samples = archive["samples"]
    columns = []
    row_count = len(samples)
    for index, column in enumerate(archive["columns"]):
        declared = column["dimension1"]
        in_scope = row_count if declared is None else min(declared, row_count)
        populated = sum(bool(samples[row]["values"][index].strip())
                        for row in range(in_scope))
        summary = {
            **column,
            "populated_rows": populated,
            "blank_rows": in_scope - populated,
            "declared_slots_without_rows": None if declared is None else max(0, declared - row_count),
            "rows_beyond_declared_extent": None if declared is None else max(0, row_count - declared),
        }
        if include_coverage_runs:
            # Runs describe actual rows only, not missing declared records
            # or auxiliary padding outside this particular vector.
            runs, first = [], None
            for ordinal in range(1, in_scope + 1):
                blank = not samples[ordinal - 1]["values"][index].strip()
                if blank and first is None:
                    first = ordinal
                elif not blank and first is not None:
                    runs.append([first, ordinal - 1])
                    first = None
            if first is not None:
                runs.append([first, in_scope])
            summary["blank_data_value_ordinal_runs"] = runs
        columns.append(summary)
    return {
        "schema": STRUCTURE_SCHEMA,
        "data_value_rows": row_count,
        "preamble_rows": len(archive["preamble"]),
        "columns": columns,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, help="UTF-8 or BOM-marked UTF-16 text export")
    cli.add_argument("--delimiter", choices=["comma", "tab"], required=True)
    cli.add_argument("--source-sha256", help="require this independently recorded raw-byte SHA-256")
    cli.add_argument("--structure-only", action="store_true",
                     help="report declared metadata and presence counts without sample/preamble values")
    cli.add_argument("--coverage-runs", action="store_true",
                     help="with --structure-only, include closed one-based runs of existing blank rows")
    args = cli.parse_args(argv)
    if args.coverage_runs and not args.structure_only:
        cli.error("--coverage-runs requires --structure-only")
    try:
        with open_measurement_text(args.file, args.source_sha256) as file:
            archive = read_export(file, delimiter={"comma": ",", "tab": "\t"}[args.delimiter])
    except (OSError, ValueError, csv.Error) as exc:
        cli.exit(2, f"error: {exc}\n")
    json.dump(describe_structure(archive, include_coverage_runs=args.coverage_runs)
              if args.structure_only else archive,
              sys.stdout, ensure_ascii=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
