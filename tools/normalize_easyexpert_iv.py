#!/usr/bin/env python3
"""Convert explicit I/V columns from one tagged EasyEXPERT By Row text export."""

import argparse
import csv
from pathlib import Path
import tempfile

if __package__:
    from .normalize_iv_csv import (CURRENT_UNITS, VOLTAGE_UNITS, normalize,
                                   open_measurement_text, publish_measurement_csv)
    from .read_easyexpert_tagged import read_export
else:
    from normalize_iv_csv import (CURRENT_UNITS, VOLTAGE_UNITS, normalize,
                                  open_measurement_text, publish_measurement_csv)
    from read_easyexpert_tagged import read_export

DELIMITERS = {"comma": ",", "tab": "\t"}


def convert(source, output, *, voltage, current, status=None, delimiter=","):
    """Convert using the declared units; never infer a channel's physical meaning."""
    report = read_export(source, delimiter=delimiter)
    channels = {column["name"]: (i, column["unit"], column["dimension1"])
                for i, column in enumerate(report["columns"])}
    selected = [voltage, current] + ([status] if status is not None else [])
    if len(set(selected)) != len(selected):
        raise ValueError("voltage, current and status must select different columns")
    for name in selected:
        if name not in channels:
            raise ValueError(f"Data Name does not contain {name!r}")
    voltage_size, current_size = channels[voltage][2], channels[current][2]
    if voltage_size is not None and current_size is not None and voltage_size != current_size:
        raise ValueError(f"selected voltage/current columns disagree on Dimension1 "
                         f"({voltage_size} vs {current_size})")
    # Missing fields in an existing row have a known index; missing rows do
    # not. Do not silently score a shorter roster or manufacture tail slots.
    parsed = len(report["samples"])
    for name, size in ((voltage, voltage_size), (current, current_size)):
        if size is not None and size > parsed:
            raise ValueError(f"selected channel {name!r} declares Dimension1 {size}, "
                             f"but the block contains only {parsed} Data Value rows")
    if (voltage_size is None) != (current_size is None):
        declared = voltage_size if voltage_size is not None else current_size
        if declared < parsed:
            raise ValueError(f"ambiguous I/V extent: one selected channel declares Dimension1 "
                             f"{declared}, but the other is undeclared and the block contains "
                             f"{parsed} Data Value rows")
    # A longer auxiliary vector can keep the tagged block going beyond both
    # selected vectors. Preserve interior blank records, not auxiliary tail rows.
    selected_count = voltage_size if voltage_size is not None else parsed
    voltage_unit, current_unit = channels[voltage][1], channels[current][1]
    for name, unit, allowed in ((voltage, voltage_unit, VOLTAGE_UNITS),
                                (current, current_unit, CURRENT_UNITS)):
        if unit not in allowed:
            raise ValueError(f"Data Unit for {name!r} is {unit!r}; expected "
                             f"one of {', '.join(allowed)}")

    # A CSV adapter feeds the same strict numeric conversion as plain I/V CSV.
    # Prefix/suffix metadata has already been stripped by the narrow reader.
    indices = [channels[name][0] for name in selected]
    with tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(selected)
        for ordinal, sample in enumerate(report["samples"]):
            if ordinal == selected_count:
                break
            writer.writerow([sample["values"][i] for i in indices])
        table.seek(0)
        return normalize(table, output, voltage=voltage, current=current,
                         voltage_unit=voltage_unit, current_unit=current_unit, status=status)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="UTF-8 or BOM-marked UTF-16 tagged By Row text export")
    cli.add_argument("output", type=Path, help="new CSV; does not overwrite existing files")
    cli.add_argument("--delimiter", choices=DELIMITERS, required=True)
    cli.add_argument("--voltage", required=True, help="exact Data Name for voltage")
    cli.add_argument("--current", required=True, help="exact Data Name for current")
    cli.add_argument("--status", help="exact optional Data Name to preserve verbatim")
    cli.add_argument("--source-sha256", help="require this independently recorded raw-byte SHA-256")
    args = cli.parse_args(argv)
    try:
        with open_measurement_text(args.source, args.source_sha256) as source, \
                tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8", newline="") as result:
            convert(source, result, voltage=args.voltage, current=args.current,
                    status=args.status, delimiter=DELIMITERS[args.delimiter])
            publish_measurement_csv(result, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        cli.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
