"""Exact signed energy for paired or unpaired equal-duration waveform bins."""
import argparse
import json
from fractions import Fraction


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


def unpaired_report(voltage, current, *, bin_duration, reference=None):
    lower, upper = unpaired_energy_interval(voltage, current, bin_duration=bin_duration)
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
    args = parser.parse_args()
    if all(value is None for value in vars(args).values()):
        report = demonstrate()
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
