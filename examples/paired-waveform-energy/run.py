"""Exact signed energy for paired or unpaired equal-duration waveform bins."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import re


def energy(voltage, current):
    if not voltage or len(voltage) != len(current):
        raise ValueError("Require a nonempty common bin grid")
    # One time unit per bin, equal across all cases.
    paired = sum(v * i for v, i in zip(voltage, current))
    marginal = Fraction(sum(voltage) * sum(current), len(voltage))
    return paired, marginal


def unpaired_energy_interval(voltage, current, *, bin_duration=1):
    """Sharp signed energy bounds over all pairings on equal-duration bins.

    Inputs must be exact integers or Fractions. Both channels must describe
    the same complete bin roster; only their correspondence may be missing.
    """
    voltage, current = tuple(voltage), tuple(current)
    if not voltage or len(voltage) != len(current):
        raise ValueError("Require a nonempty common bin grid")
    if (type(bin_duration) not in (int, Fraction) or bin_duration <= 0
            or any(type(value) not in (int, Fraction)
                   for channel in (voltage, current) for value in channel)):
        raise ValueError("Require exact channel values and a positive exact bin duration")
    ascending_voltage = sorted(voltage)
    ascending_current = sorted(current)
    lower = sum(v * i for v, i in zip(ascending_voltage, reversed(ascending_current)))
    upper = sum(v * i for v, i in zip(ascending_voltage, ascending_current))
    return bin_duration * lower, bin_duration * upper


def frozen_block_energy(blocks):
    """Sharp signed energy when correspondence is known between, not within, blocks.

    Rows are (block ID, voltage multiset, current multiset, duration per bin).
    Each ID must describe a distinct, complete window under a trusted common
    assignment for both channels. Durations may vary between windows, never
    within. No independent energy uncertainty or cross-block overlap is modeled.
    """
    bounds = []
    seen = set()
    for block_id, voltage, current, duration in blocks:
        if (type(block_id) is not str or not block_id or block_id != block_id.strip()
                or block_id in seen):
            raise ValueError("Require distinct nonempty block identifiers")
        seen.add(block_id)
        voltage, current = tuple(voltage), tuple(current)
        lower, upper = unpaired_energy_interval(voltage, current, bin_duration=duration)
        bounds.append((block_id, len(voltage), lower, upper))
    if not bounds:
        raise ValueError("Require at least one complete block")
    return tuple(bounds)


def _energy_report(lower, upper, reference):
    if reference is not None and type(reference) not in (int, Fraction):
        raise ValueError("Require exact reference energy")
    report = {"signed_energy_lower": str(lower), "signed_energy_upper": str(upper)}
    if reference is not None:
        report["contrast_lower"] = str(lower - reference)
        report["contrast_upper"] = str(upper - reference)
        if upper < reference:
            ranking = "strictly_below"
        elif lower > reference:
            ranking = "strictly_above"
        elif lower == upper == reference:
            ranking = "exact_tie"
        else:
            ranking = "strict_ranking_not_identified"
        report["ranking_against_fixed_reference"] = ranking
    return report



def unpaired_report(voltage, current, *, bin_duration, reference=None):
    lower, upper = unpaired_energy_interval(voltage, current, bin_duration=bin_duration)
    return _energy_report(lower, upper, reference)


def frozen_block_report(blocks, *, reference=None):
    bounds = frozen_block_energy(blocks)
    result = _energy_report(sum(low for _, _, low, _ in bounds),
                            sum(high for _, _, _, high in bounds), reference)
    result["blocks"] = [{"block_id": name, "bin_count": size,
                         **_energy_report(low, high, None)}
                        for name, size, low, high in bounds]
    return result


def _exact_manifest(path):
    def unique_fields(items):
        record = {}
        for key, value in items:
            if key in record:
                raise ValueError("Duplicate block manifest field")
            record[key] = value
        return record

    def invalid_constant(value):
        raise ValueError(f"Not an exact finite rational number: {value}")

    def rational_token(text):
        if len(text) > 128:
            raise ValueError("Block numeric token exceeds 128 characters")
        exponent = re.search(r"[eE]([+-]?[0-9]+)$", text.rstrip())
        if exponent is not None and abs(int(exponent[1])) > 128:
            raise ValueError("Block numeric exponent exceeds 128")
        return Fraction(text)

    def number(value):
        if type(value) in (int, Fraction):
            return value
        if type(value) is str:
            return rational_token(value)
        raise ValueError("Require exact numeric or rational-string bin values")

    with Path(path).open("rb") as handle:
        content = handle.read(1_048_577)
    if len(content) > 1_048_576:
        raise ValueError("Block manifest exceeds 1 MiB")
    data = json.loads(content, parse_float=rational_token, parse_int=rational_token,
                      parse_constant=invalid_constant,
                      object_pairs_hook=unique_fields)
    if type(data) is not list or not 1 <= len(data) <= 128:
        raise ValueError("Expected 1–128 blocks")
    bin_count = 0
    for block in data:
        if type(block) is not dict or set(block) != {"id", "voltage", "current", "bin_duration"}:
            raise ValueError("Expected block id, voltage, current and bin_duration only")
        if not all(type(block[key]) is list for key in ("voltage", "current")):
            raise ValueError("Expected both channel multisets as lists")
        bin_count += max(len(block["voltage"]), len(block["current"]))
        if bin_count > 8192:
            raise ValueError("Block manifest exceeds 8192 total bin pairs")
        yield (block["id"], tuple(map(number, block["voltage"])),
               tuple(map(number, block["current"])), number(block["bin_duration"]))


def demonstrate():
    reference = energy((1, 1), (3, 4))[0]
    return {
        name: {
            "paired_energy": paired, "product_of_channel_means_times_duration": str(marginal),
            "contrast_to_fixed_reference": paired - reference,
        }
        for name, (paired, marginal) in {
            "aligned_high_with_high": energy((1, 3), (1, 3)),
            "aligned_high_with_low": energy((1, 3), (3, 1)),
        }.items()
    }


def exact_number(value):
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("expected an exact finite rational number") from exc


def channel_values(value):
    return tuple(exact_number(item) for item in value.split(","))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voltage", type=channel_values, help="comma-separated voltage values")
    parser.add_argument("--current", type=channel_values, help="comma-separated current values")
    parser.add_argument("--bin-duration", type=exact_number)
    parser.add_argument("--reference-energy", type=exact_number)
    parser.add_argument("--frozen-blocks-json", help="trusted, disjoint common channel blocks")
    args = parser.parse_args()
    if all(value is None for value in vars(args).values()):
        report = demonstrate()
    elif args.frozen_blocks_json is not None:
        if any(value is not None for value in (args.voltage, args.current, args.bin_duration)):
            parser.error("choose complete single-window channels or a frozen block manifest")
        try:
            report = frozen_block_report(_exact_manifest(args.frozen_blocks_json),
                                         reference=args.reference_energy)
        except (ValueError, OSError, ZeroDivisionError, RecursionError) as exc:
            parser.error(str(exc))
    else:
        if any(value is None for value in (args.voltage, args.current, args.bin_duration)):
            parser.error("supply both complete channel multisets and the common bin duration")
        try:
            report = unpaired_report(args.voltage, args.current,
                                     bin_duration=args.bin_duration, reference=args.reference_energy)
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
