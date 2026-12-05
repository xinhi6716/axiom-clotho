#!/usr/bin/env python3
"""Convert explicit I/V columns from one tagged EasyEXPERT By Row text export."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
from itertools import islice
from pathlib import Path
import tempfile

if __package__:
    from .normalize_iv_csv import (CURRENT_UNITS, TIME_UNITS, VOLTAGE_UNITS, _in_si, normalize,
                                   measurement_rows, open_measurement_text, publish_measurement_csv)
    from .read_easyexpert_tagged import read_export
else:
    from normalize_iv_csv import (CURRENT_UNITS, TIME_UNITS, VOLTAGE_UNITS, _in_si, normalize,
                                  measurement_rows, open_measurement_text, publish_measurement_csv)
    from read_easyexpert_tagged import read_export

DELIMITERS = {"comma": ",", "tab": "\t"}
STAGING_MEMORY_BYTES = 1024 * 1024


def _staging_csv():
    # SpooledTemporaryFile defaults to max_size=0, which never rolls over
    # automatically. Bound each extra projected/output copy; read_export
    # still materializes the native record list for extent and audit checks.
    return tempfile.SpooledTemporaryFile(max_size=STAGING_MEMORY_BYTES,
                                         mode="w+", encoding="utf-8", newline="")


def _read_command_plan(path, expected_sha256, count):
    """Require one signed voltage in volts per original zero-based row."""
    try:
        with open_measurement_text(path, expected_sha256) as source:
            records = measurement_rows(csv.reader(source, strict=True))
            if next(records, None) != ["index", "planned_command_V"]:
                raise ValueError("expected exact header index,planned_command_V")
            values = []
            for ordinal, row in enumerate(records):
                if ordinal >= count:
                    raise ValueError(f"more than {count} selected planned rows")
                if len(row) != 2 or row[0] != str(ordinal):
                    raise ValueError(f"expected exact zero-based index {ordinal} and one voltage")
                value = _in_si(row[1], 0, f"index {ordinal}")
                if not value:
                    raise ValueError(f"index {ordinal}: missing planned command voltage")
                values.append(Fraction(Decimal(value)))
            if len(values) != count:
                raise ValueError(f"expected {count} rows, got {len(values)}")
            return values
    except (OSError, csv.Error, ValueError) as exc:
        raise ValueError(f"command plan: {exc}") from exc


def convert(source, output, *, voltage, current, status=None, delimiter=",",
            include_source_line_end=False, time_channel=None, commanded_voltage=None,
            terminal_minus_command=False, require_declared_extent=False,
            require_complete_increasing_time=False, max_pointwise_gap_s=None,
            max_terminal_deviation_v=None, min_pointwise_span_s=None,
            max_endpoint_voltage_difference_v=None, max_endpoint_current_difference_a=None,
            allowed_status_tokens=None, require_complete_iv=False,
            terminal_voltage_center_v=None, terminal_voltage_tolerance_v=None,
            reference_current=None, reference_current_polarity=None,
            max_current_disagreement_a=None, differential_high=None,
            differential_low=None, max_differential_residual_v=None,
            shunt_high=None, shunt_low=None, shunt_resistance_ohm=None,
            max_shunt_residual_v=None, time_window_min_s=None, time_window_max_s=None,
            command_plan=None, command_plan_sha256=None, max_command_plan_error_v=None,
            shunt_resistance_lower_ohm=None, shunt_resistance_upper_ohm=None,
            max_sample_abs_power_w=None, max_terminal_total_variation_v=None,
            max_terminal_secant_v_per_s=None):
    """Convert with declared units; never infer a channel's physical meaning.

    A paired-current gate assumes independently acquired, already aligned
    channels and the supplied wiring convention. It does not establish
    independence, simultaneity or bounds on shared measurement error.
    Differential voltage closure likewise assumes aligned, measured legs
    referred to a common node and the declared high-minus-low convention.
    Passing establishes algebraic agreement only; shared errors or
    computing terminal voltage from those same channels can conceal faults.
    The shunt gate compares two measured nodes referred to a common node
    against R times the measured current through a known constant resistor.
    The declared wiring gives positive current from high to low. It checks
    consistency only, not channel independence, simultaneity or resistance
    calibration. Freeze a voltage tolerance that accounts for these errors.
    The fixed time window compares complete increasing exported timestamps
    only in their declared capture-local origin. It neither estimates an
    offset across captures nor certifies the ADC integration aperture.
    """
    command_plan_limit = None
    plan_options = (command_plan, command_plan_sha256, max_command_plan_error_v)
    if any(option is not None for option in plan_options):
        if (not require_declared_extent or commanded_voltage is None
                or any(option is None for option in plan_options)):
            raise ValueError("command plan comparison requires --command-plan, --command-plan-sha256, "
                             "--max-command-plan-error-v, --commanded-voltage and "
                             "--require-declared-extent")
        bound = _in_si(max_command_plan_error_v, 0, "--max-command-plan-error-v")
        if not bound or Decimal(bound) < 0:
            raise ValueError("--max-command-plan-error-v must be nonnegative")
        command_plan_limit = Fraction(Decimal(bound))
    if terminal_minus_command and (time_channel is None or commanded_voltage is None):
        raise ValueError("--terminal-minus-command requires --time-channel and --commanded-voltage")
    if require_complete_increasing_time and time_channel is None:
        raise ValueError("--require-complete-increasing-time requires --time-channel")
    gap_limit = None
    if max_pointwise_gap_s is not None:
        if time_channel is None:
            raise ValueError("--max-pointwise-gap-s requires --time-channel")
        gap_bound = _in_si(max_pointwise_gap_s, 0, "--max-pointwise-gap-s")
        if not gap_bound or Decimal(gap_bound) <= 0:
            raise ValueError("--max-pointwise-gap-s must be strictly positive")
        gap_limit = Fraction(Decimal(gap_bound))
    span_limit = None
    if min_pointwise_span_s is not None:
        if time_channel is None:
            raise ValueError("--min-pointwise-span-s requires --time-channel")
        span_bound = _in_si(min_pointwise_span_s, 0, "--min-pointwise-span-s")
        if not span_bound or Decimal(span_bound) <= 0:
            raise ValueError("--min-pointwise-span-s must be strictly positive")
        span_limit = Fraction(Decimal(span_bound))
    endpoint_limits = None
    if max_endpoint_voltage_difference_v is not None or max_endpoint_current_difference_a is not None:
        if time_channel is None or None in (max_endpoint_voltage_difference_v, max_endpoint_current_difference_a):
            raise ValueError("endpoint comparison requires --time-channel and both endpoint limits")
        limits = []
        for raw, flag in ((max_endpoint_voltage_difference_v, "--max-endpoint-voltage-difference-v"),
                          (max_endpoint_current_difference_a, "--max-endpoint-current-difference-a")):
            bound = _in_si(raw, 0, flag)
            if not bound or Decimal(bound) < 0:
                raise ValueError(f"{flag} must be nonnegative")
            value = Decimal(bound)
            limits.append((Fraction(value) if value else Fraction(0), flag))
        endpoint_limits = limits
    time_window = None
    if time_window_min_s is not None or time_window_max_s is not None:
        if time_channel is None or not require_declared_extent or None in (time_window_min_s, time_window_max_s):
            raise ValueError("fixed time window requires --time-channel, --require-declared-extent, "
                             "--time-window-min-s and --time-window-max-s")
        bounds = []
        for raw, flag in ((time_window_min_s, "--time-window-min-s"),
                          (time_window_max_s, "--time-window-max-s")):
            value = _in_si(raw, 0, flag)
            if not value:
                raise ValueError(f"{flag} must be a finite time in seconds")
            bounds.append(Fraction(Decimal(value)))
        if bounds[0] > bounds[1]:
            raise ValueError("--time-window-min-s cannot exceed --time-window-max-s")
        time_window = bounds
    secant_limit = None
    if max_terminal_secant_v_per_s is not None:
        flag = "--max-terminal-secant-v-per-s"
        if time_channel is None or not require_complete_iv or not require_declared_extent:
            raise ValueError(f"{flag} requires --time-channel, --require-complete-iv "
                             "and --require-declared-extent")
        bound = _in_si(max_terminal_secant_v_per_s, 0, flag)
        if not bound or Decimal(bound) < 0:
            raise ValueError(f"{flag} must be nonnegative")
        secant_limit = Fraction(Decimal(bound))
    strict_time = (time_window is not None or require_complete_increasing_time or gap_limit is not None
                   or span_limit is not None or endpoint_limits is not None or secant_limit is not None)
    deviation_limit = None
    if max_terminal_deviation_v is not None:
        if time_channel is None or commanded_voltage is None:
            raise ValueError("--max-terminal-deviation-v requires --time-channel and --commanded-voltage")
        deviation_bound = _in_si(max_terminal_deviation_v, 0, "--max-terminal-deviation-v")
        if not deviation_bound or Decimal(deviation_bound) < 0:
            raise ValueError("--max-terminal-deviation-v must be nonnegative")
        exact_bound = Decimal(deviation_bound)
        deviation_limit = Fraction(exact_bound) if exact_bound else Fraction(0)
    fixed_voltage_window = None
    if terminal_voltage_center_v is not None or terminal_voltage_tolerance_v is not None:
        if not require_declared_extent or None in (terminal_voltage_center_v, terminal_voltage_tolerance_v):
            raise ValueError("--terminal-voltage-center-v and --terminal-voltage-tolerance-v "
                             "must be used together with --require-declared-extent")
        center = _in_si(terminal_voltage_center_v, 0, "--terminal-voltage-center-v")
        tolerance = _in_si(terminal_voltage_tolerance_v, 0, "--terminal-voltage-tolerance-v")
        if not center or not tolerance or Decimal(tolerance) < 0:
            raise ValueError("terminal voltage center must be present and tolerance must be nonnegative")
        nominal, radius = (Fraction(value) if value else Fraction(0)
                           for value in (Decimal(center), Decimal(tolerance)))
        fixed_voltage_window = nominal - radius, nominal + radius
    current_agreement_limit = None
    reference_direction = None
    agreement_options = (reference_current, reference_current_polarity, max_current_disagreement_a)
    if any(option is not None for option in agreement_options):
        if not require_declared_extent or any(option is None for option in agreement_options):
            raise ValueError("current agreement requires --reference-current, "
                             "--reference-current-polarity, --max-current-disagreement-a "
                             "and --require-declared-extent")
        if reference_current_polarity not in ("same", "opposite"):
            raise ValueError("--reference-current-polarity must be same or opposite")
        reference_direction = 1 if reference_current_polarity == "same" else -1
        bound_a = _in_si(max_current_disagreement_a, 0, "--max-current-disagreement-a")
        if not bound_a or Decimal(bound_a) < 0:
            raise ValueError("--max-current-disagreement-a must be nonnegative")
        number = Decimal(bound_a)
        current_agreement_limit = Fraction(number) if number else Fraction(0)
    differential_limit = None
    differential_options = (differential_high, differential_low, max_differential_residual_v)
    if any(option is not None for option in differential_options):
        if not require_declared_extent or any(option is None for option in differential_options):
            raise ValueError("differential closure requires --differential-high, --differential-low, "
                             "--max-differential-residual-v and --require-declared-extent")
        bound_v = _in_si(max_differential_residual_v, 0, "--max-differential-residual-v")
        if not bound_v or Decimal(bound_v) < 0:
            raise ValueError("--max-differential-residual-v must be nonnegative")
        differential_limit = Fraction(Decimal(bound_v))
    shunt_options = (shunt_high, shunt_low, max_shunt_residual_v)
    interval_options = (shunt_resistance_lower_ohm, shunt_resistance_upper_ohm)
    shunt = None
    shunt_interval = any(option is not None for option in interval_options)
    if any(option is not None for option in (*shunt_options, shunt_resistance_ohm, *interval_options)):
        if not require_declared_extent or any(option is None for option in shunt_options):
            raise ValueError("shunt closure requires --shunt-high, --shunt-low, "
                             "--max-shunt-residual-v, --require-declared-extent, and resistance")
        if shunt_interval:
            if shunt_resistance_ohm is not None or None in interval_options:
                raise ValueError("supply both shunt resistance bounds, without --shunt-resistance-ohm")
            fields = zip(interval_options, ("--shunt-resistance-lower-ohm", "--shunt-resistance-upper-ohm"))
        elif shunt_resistance_ohm is not None:
            fields = [(shunt_resistance_ohm, "--shunt-resistance-ohm")] * 2
        else:
            raise ValueError("shunt closure requires --shunt-resistance-ohm or both resistance bounds")
        endpoints = []
        for raw, flag in fields:
            value = _in_si(raw, 0, flag)
            if not value or Decimal(value) <= 0:
                raise ValueError(f"{flag} must be strictly positive")
            endpoints.append(Fraction(Decimal(value)))
        if endpoints[0] > endpoints[1]:
            raise ValueError("shunt resistance lower bound cannot exceed upper bound")
        residual = _in_si(max_shunt_residual_v, 0, "--max-shunt-residual-v")
        if not residual or Decimal(residual) < 0:
            raise ValueError("--max-shunt-residual-v must be nonnegative")
        shunt = endpoints[0], endpoints[1], Fraction(Decimal(residual))
    if require_complete_iv and not require_declared_extent:
        raise ValueError("--require-complete-iv requires --require-declared-extent")
    sample_power_limit = None
    if max_sample_abs_power_w is not None:
        if not require_complete_iv or not require_declared_extent:
            raise ValueError("--max-sample-abs-power-w requires --require-complete-iv and --require-declared-extent")
        limit = _in_si(max_sample_abs_power_w, 0, "--max-sample-abs-power-w")
        if not limit or Decimal(limit) < 0:
            raise ValueError("--max-sample-abs-power-w must be nonnegative")
        sample_power_limit = Fraction(Decimal(limit))
    variation_limit = None
    if max_terminal_total_variation_v is not None:
        if not require_complete_iv or not require_declared_extent:
            raise ValueError("--max-terminal-total-variation-v requires --require-complete-iv "
                             "and --require-declared-extent")
        limit = _in_si(max_terminal_total_variation_v, 0, "--max-terminal-total-variation-v")
        if not limit or Decimal(limit) < 0:
            raise ValueError("--max-terminal-total-variation-v must be nonnegative")
        variation_limit = Fraction(Decimal(limit))
    allowed_status = None
    if allowed_status_tokens is not None:
        if status is None or not require_declared_extent:
            raise ValueError("--allow-status-token requires --status and --require-declared-extent")
        allowed_status = set(allowed_status_tokens)
        if not allowed_status or any(not token.strip() for token in allowed_status):
            raise ValueError("--allow-status-token requires nonblank exact status tokens")
    report = read_export(source, delimiter=delimiter)
    channels = {column["name"]: (i, column["unit"], column["dimension1"])
                for i, column in enumerate(report["columns"])}
    selected = [voltage, current] + ([status] if status is not None else [])
    if time_channel is not None:
        selected.append(time_channel)
    if commanded_voltage is not None:
        selected.append(commanded_voltage)
    if reference_current is not None:
        selected.append(reference_current)
    if differential_limit is not None:
        selected.extend((differential_high, differential_low))
    if shunt is not None:
        selected.extend((shunt_high, shunt_low))
    if len(set(selected)) != len(selected):
        raise ValueError("selected channels must refer to different columns")
    for name in selected:
        if name not in channels:
            raise ValueError(f"Data Name does not contain {name!r}")
    if require_declared_extent:
        expected_size = channels[voltage][2]
        for name in selected:
            size = channels[name][2]
            if size is None:
                raise ValueError(f"selected channel {name!r} must declare Dimension1 "
                                 "with --require-declared-extent")
            if size != expected_size:
                raise ValueError(f"selected channel {name!r} declares Dimension1 {size}, "
                                 f"not the selected voltage Dimension1 {expected_size}")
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
    if voltage_size is None and current_size is None:
        v_col, i_col = channels[voltage][0], channels[current][0]
        first_auxiliary_tail = None
        for sample in report["samples"]:
            values = sample["values"]
            if values[v_col].strip() or values[i_col].strip():
                # Auxiliaries on earlier blank I/V rows are interior, not tail.
                first_auxiliary_tail = None
            elif first_auxiliary_tail is None and any(value.strip() for value in values):
                first_auxiliary_tail = sample["source_line_end"]
        if first_auxiliary_tail is not None:
            raise ValueError(
                f"line {first_auxiliary_tail}: ambiguous I/V extent: neither selected channel "
                "declares Dimension1 and trailing rows contain only other channel values")
    # A longer auxiliary vector can keep the tagged block going beyond both
    # selected vectors. Preserve interior blank records, not auxiliary tail rows.
    selected_count = voltage_size if voltage_size is not None else parsed
    if secant_limit is not None and selected_count < 2:
        raise ValueError("--max-terminal-secant-v-per-s requires at least two selected timed records")
    if endpoint_limits is not None and selected_count < 2:
        raise ValueError("endpoint comparison requires at least two selected timed records")
    voltage_unit, current_unit = channels[voltage][1], channels[current][1]
    units_to_check = [(voltage, voltage_unit, VOLTAGE_UNITS),
                      (current, current_unit, CURRENT_UNITS)]
    if reference_current is not None:
        reference_unit = channels[reference_current][1]
        units_to_check.append((reference_current, reference_unit, CURRENT_UNITS))
    if differential_limit is not None:
        units_to_check.extend((name, channels[name][1], VOLTAGE_UNITS)
                              for name in (differential_high, differential_low))
    if shunt is not None:
        units_to_check.extend((name, channels[name][1], VOLTAGE_UNITS)
                              for name in (shunt_high, shunt_low))
    for name, unit, allowed in units_to_check:
        if unit not in allowed:
            raise ValueError(f"Data Unit for {name!r} is {unit!r}; expected "
                             f"one of {', '.join(allowed)}")

    time_unit = None
    if time_channel is not None:
        _, time_unit, time_size = channels[time_channel]
        if time_unit not in TIME_UNITS:
            raise ValueError(f"Data Unit for {time_channel!r} is {time_unit!r}; expected "
                             f"one of {', '.join(TIME_UNITS)}")
        if time_size != selected_count:
            raise ValueError(f"time channel {time_channel!r} must declare Dimension1 "
                             f"{selected_count} matching the selected I/V rows; got {time_size!r}")

    command_unit = None
    if commanded_voltage is not None:
        _, command_unit, command_size = channels[commanded_voltage]
        if command_unit not in VOLTAGE_UNITS:
            raise ValueError(f"Data Unit for {commanded_voltage!r} is {command_unit!r}; expected "
                             f"one of {', '.join(VOLTAGE_UNITS)}")
        if command_size != selected_count:
            raise ValueError(f"commanded-voltage channel {commanded_voltage!r} must declare "
                             f"Dimension1 {selected_count} matching the selected I/V rows; "
                             f"got {command_size!r}")

    planned_commands = (_read_command_plan(command_plan, command_plan_sha256, selected_count)
                        if command_plan_limit is not None else None)

    # A CSV adapter feeds the same strict numeric conversion as plain I/V CSV.
    # Prefix/suffix metadata has already been stripped by the narrow reader.
    indices = [channels[name][0] for name in selected]
    with _staging_csv() as table:
        writer = csv.writer(table)
        writer.writerow(selected)
        def selected_samples():
            return islice(report["samples"], selected_count)

        first_time = None
        previous_time = None
        previous_line = None
        first_endpoint = None
        previous_terminal = None
        previous_secant_terminal = None
        terminal_variation = Fraction(0)
        if shunt is not None:
            r_low, r_high, shunt_limit = shunt
        for ordinal, sample in enumerate(selected_samples()):
            if planned_commands is not None:
                line = sample["source_line_end"]
                value = _in_si(sample["values"][channels[commanded_voltage][0]],
                               VOLTAGE_UNITS[command_unit], f"line {line}, {commanded_voltage}")
                if not value:
                    raise ValueError(f"line {line}: missing exported command voltage "
                                     f"for command plan index {ordinal}")
                if abs(Fraction(Decimal(value)) - planned_commands[ordinal]) > command_plan_limit:
                    raise ValueError(f"line {line}: exported command voltage at index {ordinal} "
                                     "exceeds --max-command-plan-error-v")
            if require_complete_iv:
                for name, role in ((voltage, "voltage"), (current, "current")):
                    if not sample["values"][channels[name][0]].strip():
                        line = sample["source_line_end"]
                        raise ValueError(f"line {line}: missing measured {role} under --require-complete-iv")
            if sample_power_limit is not None or variation_limit is not None or secant_limit is not None:
                line = sample["source_line_end"]
                volts = _in_si(sample["values"][channels[voltage][0]],
                               VOLTAGE_UNITS[voltage_unit], f"line {line}, {voltage}")
                exact_volts = Fraction(Decimal(volts))
                if variation_limit is not None:
                    if previous_terminal is not None:
                        terminal_variation += abs(exact_volts - previous_terminal)
                    if terminal_variation > variation_limit:
                        raise ValueError(f"line {line}: recorded terminal voltage total variation "
                                         "exceeds --max-terminal-total-variation-v")
                    previous_terminal = exact_volts
            if sample_power_limit is not None:
                amperes = _in_si(sample["values"][channels[current][0]],
                                 CURRENT_UNITS[current_unit], f"line {line}, {current}")
                if abs(exact_volts * Fraction(Decimal(amperes))) > sample_power_limit:
                    raise ValueError(f"line {line}: measured sample |V*I| exceeds --max-sample-abs-power-w")
            if allowed_status is not None:
                token = sample["values"][channels[status][0]]
                if token not in allowed_status:
                    line = sample["source_line_end"]
                    reason = "missing" if not token.strip() else "not approved"
                    raise ValueError(f"line {line}: required status token {reason} "
                                     "under --allow-status-token")
            if strict_time or deviation_limit is not None:
                line = sample["source_line_end"]
                label = f"line {line}, {time_channel}"
                time_value = _in_si(sample["values"][channels[time_channel][0]],
                                    TIME_UNITS[time_unit], label)
                if not time_value:
                    raise ValueError(f"{label}: missing required pointwise timestamp")
                exact_time = Decimal(time_value)
                if strict_time and previous_time is not None and exact_time <= previous_time:
                    raise ValueError(f"{label}: timestamp must be strictly increasing")
                if time_window is not None and not time_window[0] <= Fraction(exact_time) <= time_window[1]:
                    raise ValueError(f"{label}: timestamp is outside the fixed time window")
                if gap_limit is not None and previous_time is not None:
                    # Fraction avoids Decimal context rounding when absolute
                    # source timestamps dwarf the last printed digits.
                    start = Fraction(previous_time) if previous_time else Fraction(0)
                    end = Fraction(exact_time) if exact_time else Fraction(0)
                    if end - start > gap_limit:
                        raise ValueError(f"{label}: gap from preceding line {previous_line} "
                                         f"exceeds --max-pointwise-gap-s {gap_bound}")
                if secant_limit is not None:
                    if previous_secant_terminal is not None:
                        delta = Fraction(exact_time) - Fraction(previous_time)
                        if abs(exact_volts - previous_secant_terminal) > secant_limit * delta:
                            raise ValueError(f"{label}: recorded terminal secant from line {previous_line} "
                                             "exceeds --max-terminal-secant-v-per-s")
                    previous_secant_terminal = exact_volts
                if first_time is None:
                    first_time, first_line = exact_time, line
                previous_time, previous_line = exact_time, line
            if deviation_limit is not None:
                terminal = _in_si(sample["values"][channels[voltage][0]],
                                  VOLTAGE_UNITS[voltage_unit], f"line {line}, {voltage}")
                command = _in_si(sample["values"][channels[commanded_voltage][0]],
                                 VOLTAGE_UNITS[command_unit], f"line {line}, {commanded_voltage}")
                if not terminal or not command:
                    raise ValueError(f"line {line}: terminal and commanded voltages required "
                                     "with --max-terminal-deviation-v")
                left, right = (Fraction(value) if value else Fraction(0)
                               for value in (Decimal(terminal), Decimal(command)))
                if abs(left - right) > deviation_limit:
                    raise ValueError(f"line {line}: absolute terminal/command difference "
                                     f"exceeds --max-terminal-deviation-v {deviation_bound}")
            if fixed_voltage_window is not None:
                label = f"line {sample['source_line_end']}, {voltage}"
                value = _in_si(sample["values"][channels[voltage][0]],
                               VOLTAGE_UNITS[voltage_unit], label)
                if not value:
                    raise ValueError(f"{label}: missing measured voltage for fixed terminal-voltage window")
                lo, hi = fixed_voltage_window
                number = Decimal(value)
                exact = Fraction(number) if number else Fraction(0)
                if not lo <= exact <= hi:
                    raise ValueError(f"{label}: measured voltage falls outside the fixed terminal-voltage window")
            if current_agreement_limit is not None:
                paired = []
                for name, unit in ((current, current_unit), (reference_current, reference_unit)):
                    label = f"line {sample['source_line_end']}, {name}"
                    value = _in_si(sample["values"][channels[name][0]], CURRENT_UNITS[unit], label)
                    if not value:
                        raise ValueError(f"{label}: missing measured current for pointwise agreement")
                    number = Decimal(value)
                    paired.append(Fraction(number) if number else Fraction(0))
                if abs(paired[0] - reference_direction * paired[1]) > current_agreement_limit:
                    raise ValueError(f"line {sample['source_line_end']}: signed currents "
                                     f"{current!r} and {reference_current!r} disagree by more than "
                                     f"--max-current-disagreement-a {bound_a}")
            if differential_limit is not None:
                line_number = sample["source_line_end"]
                voltages = []
                for name in (voltage, differential_high, differential_low):
                    column, unit, _ = channels[name]
                    label = f"line {line_number}, {name}"
                    value = _in_si(sample["values"][column], VOLTAGE_UNITS[unit], label)
                    if not value:
                        raise ValueError(f"{label}: missing measured voltage for differential closure")
                    voltages.append(Fraction(Decimal(value)))
                terminal, high, low = voltages
                if abs(terminal - (high - low)) > differential_limit:
                    raise ValueError(f"line {line_number}: measured differential residual for "
                                     f"{voltage!r} vs {differential_high!r} minus {differential_low!r} "
                                     f"exceeds --max-differential-residual-v {bound_v}")
            if shunt is not None:
                line_number = sample["source_line_end"]
                observed = []
                for name, units in ((shunt_high, VOLTAGE_UNITS), (shunt_low, VOLTAGE_UNITS),
                                    (current, CURRENT_UNITS)):
                    column, unit, _ = channels[name]
                    label = f"line {line_number}, {name}"
                    value = _in_si(sample["values"][column], units[unit], label)
                    if not value:
                        raise ValueError(f"{label}: missing measured value for shunt closure")
                    observed.append(Fraction(Decimal(value)))
                high, low, measured_current = observed
                drop = high - low
                if shunt_interval:
                    if measured_current == 0:
                        feasible = abs(drop) <= shunt_limit
                    else:
                        edges = sorted(((drop - shunt_limit) / measured_current,
                                        (drop + shunt_limit) / measured_current))
                        r_low, r_high = max(r_low, edges[0]), min(r_high, edges[1])
                        feasible = r_low <= r_high
                    if not feasible:
                        raise ValueError(f"line {line_number}: no shared shunt resistance "
                                         "within the declared bounds fits all rows through this line")
                elif abs(drop - r_low * measured_current) > shunt_limit:
                    raise ValueError(f"line {line_number}: measured shunt residual for "
                                     f"{shunt_high!r} minus {shunt_low!r} versus "
                                     f"resistance times signed {current!r} exceeds "
                                     f"--max-shunt-residual-v {residual}")
            if endpoint_limits is not None and ordinal in (0, selected_count - 1):
                endpoint = []
                for name, power in ((voltage, VOLTAGE_UNITS[voltage_unit]),
                                    (current, CURRENT_UNITS[current_unit])):
                    label = f"line {line}, {name}"
                    value = _in_si(sample["values"][channels[name][0]], power, label)
                    if not value:
                        raise ValueError(f"{label}: missing required endpoint measurement")
                    number = Decimal(value)
                    endpoint.append(Fraction(number) if number else Fraction(0))
                if ordinal == 0:
                    first_endpoint = endpoint
                else:
                    for start, end, (limit, flag) in zip(first_endpoint, endpoint, endpoint_limits):
                        if abs(end - start) > limit:
                            raise ValueError(f"lines {first_line}–{line}: signed endpoint measurements "
                                             f"differ by more than {flag}")
            writer.writerow([sample["values"][i] for i in indices])
        if span_limit is not None:
            if selected_count < 2:
                raise ValueError("--min-pointwise-span-s requires at least two selected timed records")
            start = Fraction(first_time) if first_time else Fraction(0)
            end = Fraction(previous_time) if previous_time else Fraction(0)
            if end - start < span_limit:
                raise ValueError(f"lines {first_line}–{previous_line}, {time_channel}: elapsed selected span "
                                 f"is below --min-pointwise-span-s {span_bound}")
        table.seek(0)
        return normalize(table, output, voltage=voltage, current=current,
                         voltage_unit=voltage_unit, current_unit=current_unit, status=status,
                         include_source_line_end=include_source_line_end,
                         source_line_ends=(sample["source_line_end"] for sample in selected_samples()),
                         time_channel=time_channel, time_unit=time_unit,
                         commanded_voltage=commanded_voltage, commanded_voltage_unit=command_unit,
                         terminal_minus_command=terminal_minus_command)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="UTF-8 or BOM-marked UTF-16 tagged By Row text export")
    cli.add_argument("output", type=Path, help="new CSV; does not overwrite existing files")
    cli.add_argument("--delimiter", choices=DELIMITERS, required=True)
    cli.add_argument("--voltage", required=True, help="exact Data Name for voltage")
    cli.add_argument("--current", required=True, help="exact Data Name for current")
    cli.add_argument("--status", help="exact optional Data Name to preserve verbatim")
    cli.add_argument("--time-channel", help="exact optional pointwise time Data Name (no inferred clock)")
    cli.add_argument("--time-window-min-s",
                     help="inclusive earliest timestamp within the declared native time origin (seconds)")
    cli.add_argument("--time-window-max-s",
                     help="inclusive latest timestamp within the same origin; rejects rather than trimming")
    cli.add_argument("--commanded-voltage",
                     help="exact optional command Data Name; declares --voltage is separately measured terminal voltage")
    cli.add_argument("--command-plan", type=Path,
                     help="separate frozen CSV with index,planned_command_V for each selected row")
    cli.add_argument("--command-plan-sha256", help="independently frozen full raw-byte plan SHA-256")
    cli.add_argument("--max-command-plan-error-v",
                     help="inclusive nonnegative absolute command-to-plan tolerance in volts")
    cli.add_argument("--terminal-minus-command", action="store_true",
                     help="append measured minus commanded voltage only on explicitly timed rows")
    cli.add_argument("--require-declared-extent", action="store_true",
                     help="require matching Dimension1 for all explicitly selected channels")
    cli.add_argument("--require-complete-increasing-time", action="store_true",
                     help="require a timestamp on every selected record, strictly increasing exactly")
    cli.add_argument("--max-pointwise-gap-s",
                     help="require a complete increasing clock and bound adjacent selected records in seconds")
    cli.add_argument("--min-pointwise-span-s",
                     help="require a complete increasing clock and a minimum first-to-last selected span in seconds")
    cli.add_argument("--max-terminal-deviation-v",
                     help="require paired timed voltages within this absolute difference in volts")
    cli.add_argument("--max-endpoint-voltage-difference-v",
                     help="maximum absolute difference of first/last signed measured voltage in volts")
    cli.add_argument("--max-endpoint-current-difference-a",
                     help="maximum absolute difference of first/last signed measured current in amps")
    cli.add_argument("--require-complete-iv", action="store_true",
                     help="require observations in both measured I/V columns at each selected point")
    cli.add_argument("--terminal-voltage-center-v",
                     help="signed nominal measured terminal voltage for a fixed-bias read, in volts")
    cli.add_argument("--terminal-voltage-tolerance-v",
                     help="nonnegative symmetric tolerance in volts for every selected measured voltage")
    cli.add_argument("--reference-current",
                     help="exact Data Name of a separately measured paired current; "
                          "used only for the gate, not exported")
    cli.add_argument("--reference-current-polarity", choices=("same", "opposite"),
                     help="explicit reference sign relative to --current per known wiring convention")
    cli.add_argument("--max-current-disagreement-a",
                     help="maximum absolute signed current difference in amps at every declared row")
    cli.add_argument("--differential-high",
                     help="exact Data Name of measured positive leg relative to a common node")
    cli.add_argument("--differential-low",
                     help="exact Data Name of measured negative leg relative to the same node")
    cli.add_argument("--max-differential-residual-v",
                     help="max absolute residual between measured terminal V and high minus low, in volts")
    cli.add_argument("--shunt-high",
                     help="exact Data Name of measured shunt node from which positive current flows")
    cli.add_argument("--shunt-low",
                     help="exact Data Name of the other measured shunt node, same voltage reference")
    cli.add_argument("--shunt-resistance-ohm",
                     help="known positive constant series shunt resistance, in ohms")
    cli.add_argument("--shunt-resistance-lower-ohm",
                     help="inclusive lower bound for one shared positive shunt resistance")
    cli.add_argument("--shunt-resistance-upper-ohm",
                     help="inclusive upper bound for one shared positive shunt resistance")
    cli.add_argument("--max-shunt-residual-v",
                     help="max absolute residual between the shunt voltage drop and R times "
                          "measured current, in volts; the shunt columns are not exported")
    cli.add_argument("--max-sample-abs-power-w",
                     help="inclusive cap on measured same-row |V*I| in watts")
    cli.add_argument("--max-terminal-total-variation-v",
                     help="inclusive cap on the sum of adjacent absolute recorded voltage changes")
    cli.add_argument("--max-terminal-secant-v-per-s",
                     help="inclusive cap on adjacent recorded |dV|/dt in V/s")
    cli.add_argument("--allow-status-token", action="append",
                     help="exact admitted status token at every selected record (repeatable)")
    cli.add_argument("--source-line-end", action="store_true",
                     help="append the original one-based physical ending line of each Data Value record")
    cli.add_argument("--source-sha256", help="require this independently recorded raw-byte SHA-256")
    args = cli.parse_args(argv)
    try:
        with open_measurement_text(args.source, args.source_sha256) as source, \
                _staging_csv() as result:
            convert(source, result, voltage=args.voltage, current=args.current,
                    status=args.status, delimiter=DELIMITERS[args.delimiter],
                    include_source_line_end=args.source_line_end, time_channel=args.time_channel,
                    commanded_voltage=args.commanded_voltage,
                    terminal_minus_command=args.terminal_minus_command,
                    require_declared_extent=args.require_declared_extent,
                    require_complete_increasing_time=args.require_complete_increasing_time,
                    max_pointwise_gap_s=args.max_pointwise_gap_s,
                    max_terminal_deviation_v=args.max_terminal_deviation_v,
                    min_pointwise_span_s=args.min_pointwise_span_s,
                    max_endpoint_voltage_difference_v=args.max_endpoint_voltage_difference_v,
                    max_endpoint_current_difference_a=args.max_endpoint_current_difference_a,
                    allowed_status_tokens=args.allow_status_token,
                    require_complete_iv=args.require_complete_iv,
                    terminal_voltage_center_v=args.terminal_voltage_center_v,
                    terminal_voltage_tolerance_v=args.terminal_voltage_tolerance_v,
                    reference_current=args.reference_current,
                    reference_current_polarity=args.reference_current_polarity,
                    max_current_disagreement_a=args.max_current_disagreement_a,
                    differential_high=args.differential_high,
                    differential_low=args.differential_low,
                    max_differential_residual_v=args.max_differential_residual_v,
                    shunt_high=args.shunt_high, shunt_low=args.shunt_low,
                    shunt_resistance_ohm=args.shunt_resistance_ohm,
                    max_shunt_residual_v=args.max_shunt_residual_v,
                    shunt_resistance_lower_ohm=args.shunt_resistance_lower_ohm,
                    shunt_resistance_upper_ohm=args.shunt_resistance_upper_ohm,
                    time_window_min_s=args.time_window_min_s,
                    time_window_max_s=args.time_window_max_s,
                    command_plan=args.command_plan, command_plan_sha256=args.command_plan_sha256,
                    max_command_plan_error_v=args.max_command_plan_error_v,
                    max_sample_abs_power_w=args.max_sample_abs_power_w,
                    max_terminal_total_variation_v=args.max_terminal_total_variation_v,
                    max_terminal_secant_v_per_s=args.max_terminal_secant_v_per_s)
            publish_measurement_csv(result, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        cli.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
