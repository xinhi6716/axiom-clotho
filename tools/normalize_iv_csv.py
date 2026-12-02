#!/usr/bin/env python3
"""Normalize a named-column I–V CSV for the local Clotho 3D workbench."""

import argparse
import codecs
from contextlib import contextmanager
import csv
from decimal import Decimal, DecimalException, localcontext
import hashlib
import io
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile

VOLTAGE_UNITS = {"V": 0, "mV": -3, "uV": -6, "µV": -6, "μV": -6}
CURRENT_UNITS = {"A": 0, "mA": -3, "uA": -6, "µA": -6, "μA": -6, "nA": -9, "pA": -12, "fA": -15}
TIME_UNITS = {"s": 0, "ms": -3, "us": -6, "µs": -6, "μs": -6, "ns": -9}
DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@contextmanager
def _decode_measurement(binary):
    signature = binary.read(4)
    binary.seek(0)
    if signature.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        raise ValueError("UTF-32 is not supported; export as UTF-8 or BOM-marked UTF-16")
    encoding = "utf-16" if signature.startswith(
        (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    with io.TextIOWrapper(binary, encoding=encoding, newline="") as source:
        yield source


@contextmanager
def open_measurement_text(path, expected_sha256=None):
    """Decode the input, or only a private snapshot of the exact pinned bytes."""
    if expected_sha256 is not None and not re.fullmatch("[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("source SHA-256 must be exactly 64 hexadecimal characters")
    # Check the opened object, not a pathname that may change before open.
    # NONBLOCK keeps a POSIX FIFO with no writer from blocking before fstat.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("measurement input must be a regular file")
        binary = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with binary:
        if expected_sha256 is None:
            with _decode_measurement(binary) as source:
                yield source
            return
        # Hash the bytes that go into the snapshot, then parse the same bytes;
        # do not seek back into, or reopen, a potentially changed original.
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as snapshot:
            digest = hashlib.sha256()
            for chunk in iter(lambda: binary.read(64 * 1024), b""):
                digest.update(chunk)
                snapshot.write(chunk)
            if digest.hexdigest() != expected_sha256.lower():
                raise ValueError("source SHA-256 mismatch; refusing to process different bytes")
            snapshot.seek(0)
            with _decode_measurement(snapshot) as source:
                yield source


def measurement_rows(reader):
    """Reject text corruption before projection, retaining source CSV spans."""
    while True:
        first = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            end = max(first, reader.line_num)
            where = f"line {first}" if first == end else f"lines {first}-{end}"
            raise csv.Error(f"{where}: malformed CSV record ({exc})") from None
        if any("\0" in cell for cell in row):
            raise ValueError(f"line {reader.line_num}: NUL character in measurement CSV record")
        yield row


def _in_si(value, power, label):
    raw = value.strip()
    if not raw:
        return ""
    if len(raw) > 256 or not NUMBER.fullmatch(raw):
        raise ValueError(f"{label}: expected a finite decimal number or a blank")
    try:
        sign, digits, exponent = Decimal(raw).as_tuple()
        # Shifting the exponent is exact and does not round to the Decimal context.
        scaled = Decimal((sign, digits, exponent + power))
        plotted = float(scaled)
    except (DecimalException, OverflowError, ValueError):
        raise ValueError(f"{label}: unsupported numeric range") from None
    return _plottable_si(scaled, plotted, label)


def _plottable_si(scaled, plotted, label):
    if not math.isfinite(plotted) or (not scaled.is_zero() and plotted == 0):
        raise ValueError(f"{label}: outside the workbench numeric range")
    return str(scaled)


def _terminal_delta(terminal, command, label):
    left, right = (Decimal(v) for v in (terminal, command))
    # A decimal zero with an extreme written exponent must not inflate the
    # arithmetic context; distinct nonzero operands are already range checked.
    if left.is_zero():
        difference = right.copy_negate() if not right.is_zero() else Decimal(0)
    elif right.is_zero():
        difference = left
    else:
        with localcontext() as ctx:
            exponent = min(left.as_tuple().exponent, right.as_tuple().exponent)
            ctx.prec = max(left.adjusted(), right.adjusted()) - exponent + 2
            difference = left - right
    return _plottable_si(difference, float(difference), label)


def normalize(source, output, *, voltage, current, voltage_unit, current_unit,
              status=None, delimiter=",", include_source_line_end=False, source_line_ends=None,
              time_channel=None, time_unit=None,
              commanded_voltage=None, commanded_voltage_unit=None, terminal_minus_command=False):
    """Preserve source record order, missing values and optional raw status."""
    if terminal_minus_command and (time_channel is None or commanded_voltage is None):
        raise ValueError("terminal-minus-command requires explicitly selected time and command channels")
    reader = csv.reader(source, delimiter=delimiter, strict=True)
    writer = csv.writer(output, lineterminator="\r\n")
    rows = measurement_rows(reader)
    header = next(rows, None)
    if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError("expected a single header with distinct, nonblank column names")
    selected = [voltage, current] + ([status] if status is not None else [])
    if time_channel is not None:
        if time_unit not in TIME_UNITS:
            raise ValueError("a selected time channel requires a supported declared time unit")
        selected.append(time_channel)
    if commanded_voltage is not None:
        if commanded_voltage_unit not in VOLTAGE_UNITS:
            raise ValueError("a selected command channel requires a supported declared voltage unit")
        selected.append(commanded_voltage)
    if len(set(selected)) != len(selected):
        raise ValueError("selected channels must refer to different columns")
    for name in selected:
        if name not in header:
            raise ValueError(f"selected column not found: {name!r}")
    columns = {name: header.index(name) for name in selected}
    extra_fields = ["status_raw"] if status is not None else []
    if include_source_line_end:
        extra_fields.append("source_line_end")
    if time_channel is not None:
        extra_fields.extend(("time_raw", "time_unit", "time_s"))
    if commanded_voltage is not None:
        extra_fields.extend(("commanded_voltage_raw", "commanded_voltage_unit", "commanded_voltage_V"))
    if terminal_minus_command:
        extra_fields.append("terminal_minus_command_V")
    writer.writerow(["index", "voltage_V", "current_A", *extra_fields])
    source_positions = iter(source_line_ends) if source_line_ends is not None else None
    count = 0
    for row in rows:
        if not row:  # Blank physical line outside a quoted field is not a CSV record.
            continue
        position = reader.line_num if source_positions is None else next(source_positions, None)
        if position is None:
            raise ValueError("source line mapping is shorter than measurement records")
        if len(row) != len(header):
            raise ValueError(f"line {position}: expected {len(header)} fields, got {len(row)}")
        v = _in_si(row[columns[voltage]], VOLTAGE_UNITS[voltage_unit], f"line {position}, {voltage}")
        i = _in_si(row[columns[current]], CURRENT_UNITS[current_unit], f"line {position}, {current}")
        result = [count, v, i]
        if status is not None:
            result.append(row[columns[status]])
        if include_source_line_end:
            result.append(position)
        if time_channel is not None:
            time_raw = row[columns[time_channel]]
            time_s = _in_si(time_raw, TIME_UNITS[time_unit], f"line {position}, {time_channel}")
            result.extend((time_raw, time_unit, time_s))
        if commanded_voltage is not None:
            raw = row[columns[commanded_voltage]]
            command_v = _in_si(raw, VOLTAGE_UNITS[commanded_voltage_unit],
                               f"line {position}, {commanded_voltage}")
            result.extend((raw, commanded_voltage_unit, command_v))
        if terminal_minus_command:
            result.append(_terminal_delta(v, command_v, f"line {position}, terminal minus command")
                          if v and command_v and time_s else "")
        writer.writerow(result)
        count += 1
    if source_positions is not None and next(source_positions, None) is not None:
        raise ValueError("source line mapping is longer than measurement records")
    if not count:
        raise ValueError("no measurement records found")
    return count


def publish_measurement_csv(spool, path):
    """Publish the full spool as a new file without exposing an incomplete CSV."""
    spool.seek(0)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent,
                prefix=".clotho-measurement-", suffix=".tmp", delete=False) as output:
            staged = Path(output.name)
            shutil.copyfileobj(spool, output)
            output.flush()
            os.fsync(output.fileno())
        # The closed sibling and destination are on the same filesystem.
        # A competing destination, including a dangling symlink, must win.
        # os.replace would clobber it; opening the destination would expose
        # partially copied bytes. Fail closed if hard links are unsupported.
        os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="regular UTF-8 or BOM-marked UTF-16 input file")
    parser.add_argument("output", type=Path, help="new file; existing files are never overwritten")
    parser.add_argument("--voltage", required=True, help="exact header for voltage")
    parser.add_argument("--current", required=True, help="exact header for current")
    parser.add_argument("--voltage-unit", required=True, choices=VOLTAGE_UNITS)
    parser.add_argument("--current-unit", required=True, choices=CURRENT_UNITS)
    parser.add_argument("--status", help="exact header for optional verbatim status")
    parser.add_argument("--delimiter", choices=DELIMITERS, default="comma")
    parser.add_argument("--source-line-end", action="store_true",
                        help="append the original one-based physical ending line of each record")
    parser.add_argument("--source-sha256", help="require this independently recorded raw-byte SHA-256")
    args = parser.parse_args(argv)
    try:
        with open_measurement_text(args.source, args.source_sha256) as source, \
                tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8", newline="") as spool:
            normalize(source, spool, voltage=args.voltage, current=args.current,
                      voltage_unit=args.voltage_unit, current_unit=args.current_unit,
                      status=args.status, delimiter=DELIMITERS[args.delimiter],
                      include_source_line_end=args.source_line_end)
            publish_measurement_csv(spool, args.output)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
