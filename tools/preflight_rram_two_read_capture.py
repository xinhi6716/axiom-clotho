"""Check a PBA-like nominal-one-second ADC-code capture, not retention eligibility."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
from itertools import combinations
import json
from math import fsum
import os
from pathlib import Path
import re
import stat

FIELDS = ("addr", "i", "timept", "time", "after_write", "after_relax")
INTEGER = re.compile(r"[0-9]{1,9}", re.ASCII)
DECIMAL = re.compile(r"[0-9]{1,2}(?:\.[0-9]{1,30})?", re.ASCII)
CAPTURE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", re.ASCII)
LANES = frozenset(range(16))
MAX_BYTES = 8 * 1024 * 1024
MIN_ADC_CODE, MAX_ADC_CODE = 2, 64
MAX_ADC_EXCURSION = MAX_ADC_CODE - MIN_ADC_CODE


def checked_integer(value):
    if not INTEGER.fullmatch(value):
        raise ValueError("address, lane, timepoint and ADC codes must be unsigned decimal integers")
    return int(value)


def observable_fingerprint(groups):
    """Digest the six validated native fields, not metadata or user labels."""
    digest = hashlib.sha256(b"clotho.two_read.required_observables.v1\n")
    for address, (elapsed, pairs) in sorted(groups.items()):
        whole, _, fraction = format(elapsed, "f").partition(".")
        # Strip representational zeros without Decimal.normalize() rounding
        # ambient-context precision for near-identical elapsed values.
        timestamp = whole + "." + fraction.rstrip("0")
        for lane, (initial, final) in sorted(pairs.items()):
            digest.update(f"{address},{lane},1,{timestamp},{initial},{final}\n".encode("ascii"))
    return digest.digest()


def planned_addresses(specs):
    plan = {}
    for capture, chip, expression in specs or ():
        if not CAPTURE_ID.fullmatch(capture) or not CAPTURE_ID.fullmatch(chip):
            raise ValueError("invalid planned capture or chip identity")
        key = capture, chip
        if key in plan:
            raise ValueError("duplicate sparse address plan for capture/chip")
        tokens = expression.split(",")
        if not all(INTEGER.fullmatch(token) for token in tokens):
            raise ValueError("sparse address plan requires comma-separated unsigned addresses")
        addresses = {int(token) for token in tokens}
        if len(addresses) != len(tokens):
            raise ValueError("duplicate address in sparse plan")
        plan[key] = addresses
    return plan


def ordered_profile(pairs):
    return bytes(code for lane in range(16) for code in pairs[lane])


def paired_code_multiset(pairs):
    """Discard lane labels, not the within-lane (initial, final) pairing."""
    return bytes(code for pair in sorted(pairs.values()) for code in pair)


class ADCAddressRelabel:
    """Audit exact code-vector equality across different captures and addresses."""

    def __init__(self, profile_key=ordered_profile):
        self.profile_key = profile_key
        self.profiles = defaultdict(Counter)
        self.address_counts = Counter()
        self.population = 0
        self.chip_population = Counter()
        self.chip_address_counts = Counter()

    def observe(self, groups, chip_id):
        self.address_counts.update(groups.keys())
        self.chip_address_counts.update((chip_id, address) for address in groups)
        capture_size = len(groups)
        self.population += capture_size
        self.chip_population[chip_id] += capture_size
        by_profile = defaultdict(list)
        for address, (_, pairs) in groups.items():
            by_profile[self.profile_key(pairs)].append(address)
        for profile, addresses in by_profile.items():
            k = len(addresses)
            self.profiles[profile].update((chip_id, address, k, capture_size) for address in addresses)

    def report(self):
        matched_profiles = matched_pairs = participating_rows = 0
        eligible_partner_sum = comparable_rows = 0
        same_chip_eligible_sum = same_chip_match_sum = 0
        for entries in self.profiles.values():
            population = sum(entries.values())
            by_address = Counter()
            by_chip = Counter()
            by_chip_address = Counter()
            for (chip, address, _, _), count in entries.items():
                by_address[address] += count
                by_chip[chip] += count
                by_chip_address[chip, address] += count
            # For one occurrence, remove its capture and its address
            # from possible partners. Their intersection is that one
            # occurrence, since addresses are unique in a capture.
            partners = 0
            for (chip, address, same_capture, capture_size), count in entries.items():
                # The all-profile denominator must subtract the whole
                # capture size, not just the number sharing this profile.
                opportunities = self.population - capture_size - self.address_counts[address] + 1
                eligible_partner_sum += opportunities * count
                # The same subtraction applies in the declared-chip subset:
                # every capture entry belongs to exactly one declared chip.
                chip_opportunities = self.chip_population[chip] - capture_size - self.chip_address_counts[chip, address] + 1
                same_chip_eligible_sum += chip_opportunities * count
                if opportunities:
                    comparable_rows += count
                eligible = population - same_capture - by_address[address] + 1
                partners += eligible * count
                chip_matches = by_chip[chip] - same_capture - by_chip_address[chip, address] + 1
                same_chip_match_sum += chip_matches * count
                if eligible:
                    participating_rows += count
            matched_profiles += bool(partners)
            matched_pairs += partners // 2
        return {
            "eligible_cross_capture_cross_address_pairs": eligible_partner_sum // 2,
            "address_groups_with_a_cross_capture_cross_address_opportunity": comparable_rows,
            "matched_ordered_profiles": matched_profiles,
            "matched_cross_capture_cross_address_pairs": matched_pairs,
            "address_groups_with_a_cross_capture_cross_address_match": participating_rows,
            "pairs_by_declared_chip_relation": {
                "same_declared_chip": {
                    "eligible_pairs": same_chip_eligible_sum // 2,
                    "matched_pairs": same_chip_match_sum // 2,
                },
                "different_declared_chips": {
                    "eligible_pairs": (eligible_partner_sum - same_chip_eligible_sum) // 2,
                    "matched_pairs": matched_pairs - same_chip_match_sum // 2,
                },
            },
            "interpretation": (
                "Chip strata use declared labels, not verified physical identity. "
                "Eligible pairs use different capture entries and numerical addresses. "
                "Exact ordered ADC matches exclude elapsed time. "
                "Review address remapping or quantization before drawing lineage conclusions."
            ),
        }


def lane_permutation_report(ordered, unordered):
    eligible = "eligible_cross_capture_cross_address_pairs"
    matched = "matched_cross_capture_cross_address_pairs"
    return {
        eligible: ordered[eligible],
        "lane_multiset_matching_pairs": unordered[matched],
        "ordered_matching_pairs": ordered[matched],
        "lane_multiset_only_matching_pairs": unordered[matched] - ordered[matched],
        "interpretation": (
            "Exact multiset equality permits a different permutation per pair, "
            "preserving initial/final pairing within lanes and ignoring elapsed time. "
            "Only different capture entries and numerical addresses are compared. "
            "This neither identifies a common lane mapping nor verifies capture lineage."
        ),
    }


class ADCProfileReuse:
    """Count repeated ordered code vectors, without time or provenance claims."""

    def __init__(self):
        self.address_counts = Counter()
        self.profile_counts = Counter()

    def observe(self, groups):
        for address, (_, pairs) in groups.items():
            # Each audited capture has exactly one group per address. Packing
            # lane-ordered unsigned ADC codes preserves identity without hashes.
            codes = ordered_profile(pairs)
            self.address_counts[address] += 1
            self.profile_counts[address, codes] += 1

    def report(self):
        repeated = [(address, count)
                    for (address, _), count in self.profile_counts.items() if count > 1]
        return {
            "captures_compared_by_address_only": True,
            "comparable_address_groups": sum(n for n in self.address_counts.values() if n > 1),
            "repeated_address_profile_keys": len(repeated),
            "address_groups_in_repeated_profiles": sum(n for _, n in repeated),
            "addresses_with_repeated_profiles": len({address for address, _ in repeated}),
            "interpretation": (
                "Exact ordered ADC repetition excluding elapsed time is a review signal; "
                "quantized codes alone cannot establish capture dependence or independence."
            ),
        }


def adc_common_mode(groups):
    """Describe retrospective additive-offset fit without emitting native lanes."""
    increasing = decreasing = unchanged = signed_sum = residual_sum = uniform = 0
    for _, pairs in groups.values():
        shifts = sorted(final - initial for initial, final in pairs.values())
        increasing += sum(shift > 0 for shift in shifts)
        decreasing += sum(shift < 0 for shift in shifts)
        unchanged += shifts.count(0)
        signed_sum += sum(shifts)
        # For even support every point in the median interval minimizes L1.
        # Choose the lower integer median; no interpolation or rounding needed.
        offset = shifts[(len(shifts) - 1) // 2]
        residual_sum += sum(abs(shift - offset) for shift in shifts)
        uniform += shifts[0] == shifts[-1] and shifts[0] != 0
    return {
        "increasing_lane_pairs": increasing,
        "decreasing_lane_pairs": decreasing,
        "unchanged_lane_pairs": unchanged,
        "signed_change_sum_adc_codes": signed_sum,
        "median_offset_residual_abs_error_sum_adc_codes": residual_sum,
        "address_groups_with_uniform_nonzero_shift": uniform,
        "interpretation": (
            "Change is final minus initial. A separate additive L1 offset is fit "
            "retrospectively from the same 16 observed lane pairs at each address. "
            "This is not a forecasting baseline, a correction, or evidence of a physical cause."
        ),
    }


def adc_code_boundary_transitions(groups):
    """Partition every paired observation by its initial and final code region."""
    lower, interior, upper = region_names = ("lower_endpoint", "interior", "upper_endpoint")

    def region(code):
        if code == MIN_ADC_CODE:
            return lower
        if code == MAX_ADC_CODE:
            return upper
        return interior

    transitions = {initial: {final: {"lane_pairs": 0, "persistence_abs_error_sum_adc_codes": 0}
                             for final in region_names} for initial in region_names}
    boundary_groups = 0
    for _, pairs in groups.values():
        has_endpoint = False
        for initial, final in pairs.values():
            start, stop = region(initial), region(final)
            cell = transitions[start][stop]
            cell["lane_pairs"] += 1
            cell["persistence_abs_error_sum_adc_codes"] += abs(final - initial)
            has_endpoint |= start != interior or stop != interior
        boundary_groups += has_endpoint
    return {
        "accepted_code_endpoints": [MIN_ADC_CODE, MAX_ADC_CODE],
        "address_groups_with_any_endpoint_contact": boundary_groups,
        "transitions_by_initial_then_final_region": transitions,
        "interpretation": (
            "Endpoints are the accepted codes of this parser, not verified instrument rails. "
            "Equality with either endpoint does not establish saturation, clipping, or analog drift. "
            "Every validated lane pair belongs to one cell; the error sums are in ADC codes."
        ),
    }


def adc_threshold_flow(groups):
    """Decompose code-distance into address-local marginal flow and counterflow."""
    marginal = paired = counterflow = cancellations = balanced_moving = 0
    for _, pairs in groups.values():
        width = MAX_ADC_CODE - MIN_ADC_CODE + 1
        upward = [0] * width
        downward = [0] * width
        for initial, final in pairs.values():
            if initial == final:
                continue
            diff = upward if final > initial else downward
            low, high = sorted((initial, final))
            diff[low - MIN_ADC_CODE] += 1
            diff[high - MIN_ADC_CODE] -= 1
        up = down = address_marginal = address_counterflow = 0
        for rise, fall in zip(upward, downward):
            up += rise
            down += fall
            address_marginal += abs(up - down)
            address_counterflow += min(up, down)
        marginal += address_marginal
        counterflow += address_counterflow
        paired += address_marginal + 2 * address_counterflow
        cancellations += address_counterflow > 0
        balanced_moving += address_marginal == 0 and address_counterflow > 0
    return {
        "marginal_minimum_total_absolute_distance_adc_codes": marginal,
        "paired_total_absolute_distance_adc_codes": paired,
        "opposed_crossing_pairs_summed_over_thresholds": counterflow,
        "address_groups_with_opposed_crossings": cancellations,
        "address_groups_with_unchanged_histogram_but_moving_lanes": balanced_moving,
        "interpretation": (
            "Per address, the marginal minimum is the least absolute distance over all "
            "re-pairings of the two observed code multisets; it is not a proposed remapping. "
            "Every opposite-direction crossing pair contributes two code steps to the excess "
            "matched-lane distance. Thresholds are between adjacent accepted codes, not "
            "verified hardware thresholds. Counts do not identify analog changes or causes."
        ),
    }


def adc_bottleneck_sensitivity(groups, limit):
    """Compare the paired worst lane with sharp unlabeled bounds per address.

    For absolute distance on a line, uncrossing a matching cannot increase
    its maximum pair distance, so sorted pairing attains the minimum.
    Matching the farthest opposite marginal endpoints attains the maximum.
    These alternatives do not identify any realignment or analog excursion.
    """
    observed_max = minimum_max = maximum_max = 0
    observed_gaps = unavoidable = possible = assignment_sensitive = 0
    for _, pairs in groups.values():
        matched = tuple(pairs.values())
        before, after = (sorted(channel) for channel in zip(*matched))
        observed = max(abs(a - b) for a, b in matched)
        lower = max(abs(a - b) for a, b in zip(before, after))
        upper = max(abs(before[0] - after[-1]), abs(before[-1] - after[0]))
        observed_max = max(observed_max, observed)
        minimum_max = max(minimum_max, lower)
        maximum_max = max(maximum_max, upper)
        observed_gaps += observed > limit
        unavoidable += lower > limit
        possible += upper > limit
        assignment_sensitive += lower <= limit < upper
    return {
        "strict_limit_adc_codes": limit,
        "largest_observed_worst_lane_distance_adc_codes": observed_max,
        "largest_minimum_worst_lane_distance_adc_codes": minimum_max,
        "largest_maximum_worst_lane_distance_adc_codes": maximum_max,
        "address_groups_with_observed_exceedance": observed_gaps,
        "address_groups_with_unavoidable_exceedance": unavoidable,
        "address_groups_with_possible_exceedance": possible,
        "address_groups_with_assignment_sensitive_exceedance": assignment_sensitive,
    }


def adc_ordinal_stability(groups):
    """Compare matched lane pairs within each address, never across addresses."""
    strict_same = inverted = tied_twice = ties_formed = ties_broken = affected = worst = 0
    for _, pairs in groups.values():
        inversions_here = 0
        for (initial_a, final_a), (initial_b, final_b) in combinations(pairs.values(), 2):
            start, stop = initial_a - initial_b, final_a - final_b
            if start == 0:
                tied_twice += stop == 0
                ties_broken += stop != 0
            elif stop == 0:
                ties_formed += 1
            elif (start > 0) == (stop > 0):
                strict_same += 1
            else:
                inversions_here += 1
        inverted += inversions_here
        affected += inversions_here > 0
        worst = max(worst, inversions_here)
    return {
        "within_address_unordered_lane_pairs": strict_same + inverted + tied_twice + ties_formed + ties_broken,
        "strict_at_both_reads": strict_same + inverted,
        "strict_order_preserved": strict_same,
        "strict_order_inverted": inverted,
        "tied_at_both_reads": tied_twice,
        "tie_formed_at_final_read": ties_formed,
        "tie_broken_at_final_read": ties_broken,
        "address_groups_with_strict_inversion": affected,
        "max_strict_inversions_in_one_address_group": worst,
        "interpretation": (
            "Each unordered pair of observed lanes in one address is counted once. Equal "
            "ADC codes are separated from strict rankings. Counts describe recorded ordinal "
            "stability, not physical lane identity, calibrated analog order, or a cause."
        ),
    }


def adc_offset_transfer(groups, *, diagnose_projection=False):
    """Score address-held-out additive offsets within one validated capture."""
    method_names = ("persistence", "pooled_offset", "same_lane_offset")
    relations = (("pooled_vs_persistence", 1, 0), ("same_lane_vs_persistence", 2, 0),
                 ("same_lane_vs_pooled", 2, 1))
    outcomes = ("lower_error", "equal_error", "higher_error")
    totals = dict.fromkeys(method_names, 0)
    comparisons = {name: dict.fromkeys(outcomes, 0) for name, _, _ in relations}
    if diagnose_projection:
        projected_totals = dict.fromkeys(method_names, 0)
        outside = {name: {"below_minimum": 0, "above_maximum": 0} for name in method_names}
        transitions = {
            name: {before: dict.fromkeys(outcomes, 0) for before in outcomes}
            for name, _, _ in relations
        }

    def comparison(errors, candidate, baseline):
        difference = errors[candidate] - errors[baseline]
        return outcomes[(difference > 0) - (difference < 0) + 1]

    n = len(groups)
    if n >= 2:
        vectors = [tuple(pairs[lane][1] - pairs[lane][0] for lane in range(len(LANES)))
                   for _, pairs in groups.values()]
        pooled = tuple(sorted(Counter(d for vector in vectors for d in vector).items()))
        # Only two ranks can become the lower median when one value is removed.
        lane_middle = []
        rank = (n - 2) // 2
        for shifts in zip(*vectors):
            ordered = sorted(shifts)
            lane_middle.append((ordered[rank], ordered[rank + 1]))
        pooled_rank = ((n - 1) * len(LANES) - 1) // 2
        for vector, (_, pairs) in zip(vectors, groups.values()):
            excluded = Counter(vector)
            remaining_rank = pooled_rank
            for d, count in pooled:
                remaining_rank -= count - excluded[d]
                if remaining_rank < 0:
                    common_offset = d
                    break
            lane_offsets = tuple(high if d <= low else low
                                 for d, (low, high) in zip(vector, lane_middle))
            errors = (sum(abs(d) for d in vector),
                      sum(abs(d - common_offset) for d in vector),
                      sum(abs(d - offset) for d, offset in zip(vector, lane_offsets)))
            for name, error in zip(method_names, errors):
                totals[name] += error
            for name, candidate, baseline in relations:
                comparisons[name][comparison(errors, candidate, baseline)] += 1
            if diagnose_projection:
                projected = [errors[0], 0, 0]
                for native_lane, offset in enumerate(lane_offsets):
                    initial, final = pairs[native_lane]
                    for method, prediction in ((1, initial + common_offset), (2, initial + offset)):
                        if prediction < MIN_ADC_CODE:
                            outside[method_names[method]]["below_minimum"] += 1
                            prediction = MIN_ADC_CODE
                        elif prediction > MAX_ADC_CODE:
                            outside[method_names[method]]["above_maximum"] += 1
                            prediction = MAX_ADC_CODE
                        projected[method] += abs(final - prediction)
                for name, error in zip(method_names, projected):
                    projected_totals[name] += error
                for name, candidate, baseline in relations:
                    transitions[name][comparison(errors, candidate, baseline)][
                        comparison(projected, candidate, baseline)] += 1
    report = {
        "scored_address_groups": n if n >= 2 else 0,
        "fit_address_groups_per_scored_group": n - 1 if n >= 2 else None,
        "scored_native_lane_pairs": n * len(LANES) if n >= 2 else 0,
        "abs_error_sum_adc_codes": totals if n >= 2 else dict.fromkeys(method_names),
        "address_group_comparisons": comparisons,
        "interpretation": (
            "Hold out all 16 changes at one numerical address, fitting lower-median changes "
            "pooled over remaining lanes or by the same recorded lane. Score absolute "
            "change residuals without clipping. This is a within-capture retrospective "
            "diagnostic, not a time-ordered forecast, physical calibration or chip transfer."
        ),
    }

    if diagnose_projection:
        report["accepted_code_support_projection"] = {
            "accepted_adc_code_interval": [MIN_ADC_CODE, MAX_ADC_CODE],
            "projected_abs_error_sum_adc_codes": (
                projected_totals if n >= 2 else dict.fromkeys(method_names)
            ),
            "abs_error_saved_adc_codes": (
                {name: totals[name] - projected_totals[name] for name in method_names}
                if n >= 2 else dict.fromkeys(method_names)
            ),
            "out_of_support_native_lane_predictions": outside,
            "address_group_comparison_transitions": transitions,
            "interpretation": (
                "Project each held-address predicted final code onto the accepted integer interval "
                "after fitting offsets on other addresses only. Compare all three methods on "
                "the same native lanes before and after projection; transition rows are the "
                "unprojected ordering. This removes impossible output codes, not actual analog "
                "clipping, and makes no claim about hardware rails or physical transfer."
            ),
        }
    return report


def adc_offset_embargo(groups, radius):
    """Compare the same held queries with and without a numeric address embargo."""
    if type(radius) is not int or not 0 <= radius <= 999_999_999:
        raise ValueError("ADC offset embargo radius must be an unsigned native address distance")

    addresses = sorted(groups)
    lane_count = len(LANES)
    shifts = [tuple(groups[addr][1][i][1] - groups[addr][1][i][0]
                    for i in range(lane_count)) for addr in addresses]
    k = MAX_ADC_EXCURSION
    full = [[0] * (2 * k + 1) for _ in range(lane_count + 1)]

    def adjust(hist, vector, weight):
        for lane, shift in enumerate(vector):
            hist[lane][shift + k] += weight
            hist[-1][shift + k] += weight

    for vector in shifts:
        adjust(full, vector, 1)
    embargoed = [bins.copy() for bins in full]

    def lower_median(bins, n):
        rank = (n - 1) // 2
        for j, count in enumerate(bins):
            if rank < count:
                return j - k
            rank -= count
        raise AssertionError("ADC median rank is outside the training histogram")

    def errors(hist, n, held):
        pooled = lower_median(hist[-1], n * lane_count)
        return (sum(abs(shift - pooled) for shift in held),
                sum(abs(shift - lower_median(hist[i], n)) for i, shift in enumerate(held)))

    methods = ("pooled_offset", "same_lane_offset")
    outcomes = ("lower_error", "equal_error", "higher_error")
    transition = {name: {old: dict.fromkeys(outcomes, 0) for old in outcomes}
                  for name in methods}
    support = Counter()
    persistence_sum = 0
    ordinary_sums = [0, 0]
    embargo_sums = [0, 0]
    left = right = 0
    n_addresses = len(addresses)
    for target, (addr, held) in enumerate(zip(addresses, shifts)):
        # Both boundaries move monotonically. Remove the newly entered right
        # addresses first, then restore departed left addresses. Each address
        # enters and leaves the excluded window at most once.
        while right < n_addresses and addresses[right] <= addr + radius:
            adjust(embargoed, shifts[right], -1)
            right += 1
        while addresses[left] < addr - radius:
            adjust(embargoed, shifts[left], 1)
            left += 1
        assert left <= target < right
        n = n_addresses - (right - left)
        support[n] += 1
        if not n:
            continue
        persist = sum(map(abs, held))
        adjust(full, held, -1)
        ordinary = errors(full, n_addresses - 1, held)
        adjust(full, held, 1)
        guarded = errors(embargoed, n, held)
        persistence_sum += persist
        for i, name in enumerate(methods):
            ordinary_sums[i] += ordinary[i]
            embargo_sums[i] += guarded[i]
            a = outcomes[1 + (ordinary[i] > persist) - (ordinary[i] < persist)]
            b = outcomes[1 + (guarded[i] > persist) - (guarded[i] < persist)]
            transition[name][a][b] += 1

    scored = n_addresses - support[0]
    return {
        "excluded_native_address_radius": radius,
        "scored_address_groups": scored,
        "unsupported_address_groups": support[0],
        "scored_native_lane_pairs": scored * lane_count,
        "address_groups_by_embargo_fit_group_count":
            {str(n): count for n, count in sorted(support.items())},
        "same_query_persistence_abs_error_sum_adc_codes": persistence_sum if scored else None,
        "ordinary_abs_error_sum_adc_codes": dict(zip(methods, ordinary_sums)) if scored else None,
        "embargoed_abs_error_sum_adc_codes": dict(zip(methods, embargo_sums)) if scored else None,
        "paired_order_vs_persistence_transitions": transition,
        "interpretation": (
            "Exclude all recorded addresses within the inclusive numerical radius of each "
            "held address. Refit lower medians without clipping and compare ordinary "
            "single-address holdout on exactly the same supported queries. Numerical "
            "address distance is not physical proximity, chronology or chip transfer."
        ),
    }


def adc_initial_code_offset(groups, min_fit_addresses):
    """Compare exact held-address forecasts only where the starting code has support."""
    if type(min_fit_addresses) is not int or min_fit_addresses < 1:
        raise ValueError("minimum initial-code fit addresses must be positive")

    radius = MAX_ADC_EXCURSION
    global_hist = [0] * (2 * radius + 1)
    code_hist = defaultdict(lambda: [0] * (2 * radius + 1))
    code_rows, code_addresses = Counter(), Counter()
    for _, pairs in groups.values():
        observed = set()
        for start, end in pairs.values():
            shift = end - start + radius
            global_hist[shift] += 1
            code_hist[start][shift] += 1
            code_rows[start] += 1
            observed.add(start)
        code_addresses.update(observed)

    def median(hist, count):
        rank = (count - 1) // 2
        for i, frequency in enumerate(hist):
            if rank < frequency:
                return i - radius
            rank -= frequency
        raise AssertionError("ADC median rank is outside the training histogram")

    candidates = ("persistence", "pooled_offset", "initial_code_offset")
    outcomes = ("lower_error", "equal_error", "higher_error")
    pairs_of_methods = ((2, 0), (2, 1), (1, 0))
    comparisons = {f"{candidates[i]}_vs_{candidates[j]}": dict.fromkeys(outcomes, 0)
                   for i, j in pairs_of_methods}
    lane_support = Counter()
    total_errors = dict.fromkeys(candidates, 0)
    address_counts = dict.fromkeys(("full", "partial", "none"), 0)
    scored_lanes = 0
    for _, pairs in groups.values():
        held_by_code = defaultdict(list)
        for start, end in pairs.values():
            held_by_code[start].append(end - start + radius)
        supported = []
        for code, shifts in held_by_code.items():
            support = code_addresses[code] - 1
            lane_support[support] += len(shifts)
            if support >= min_fit_addresses:
                supported.append((code, shifts))

        n = sum(len(shifts) for _, shifts in supported)
        address_counts["full" if n == len(LANES) else "partial" if n else "none"] += 1
        if not n:
            continue
        # The ordinary pooled comparator uses all other addresses, including
        # lanes whose starting codes are not evaluated at this held address.
        # All three distances are then measured on the *same* supported lanes.
        for shifts in held_by_code.values():
            for shift in shifts:
                global_hist[shift] -= 1
        pooled = median(global_hist, (len(groups) - 1) * len(LANES))
        for shifts in held_by_code.values():
            for shift in shifts:
                global_hist[shift] += 1

        errors = [0, 0, 0]
        for code, shifts in supported:
            hist = code_hist[code]
            for shift in shifts:
                hist[shift] -= 1
            conditional = median(hist, code_rows[code] - len(shifts))
            for shift in shifts:
                hist[shift] += 1
                target = shift - radius
                for i, pred in enumerate((0, pooled, conditional)):
                    errors[i] += abs(pred - target)
        scored_lanes += n
        for method, error in zip(candidates, errors):
            total_errors[method] += error
        for i, j in pairs_of_methods:
            diff = errors[i] - errors[j]
            comparisons[f"{candidates[i]}_vs_{candidates[j]}"][
                outcomes[1 + (diff > 0) - (diff < 0)]
            ] += 1

    return {
        "minimum_distinct_fit_addresses_per_initial_code": min_fit_addresses,
        "native_lane_pairs_by_distinct_fit_address_support":
            {str(n): count for n, count in sorted(lane_support.items())},
        "address_groups_by_initial_code_support": address_counts,
        "scored_native_lane_pairs": scored_lanes,
        "unsupported_native_lane_pairs": len(groups) * len(LANES) - scored_lanes,
        "same_supported_lane_abs_error_sum_adc_codes": total_errors if scored_lanes else None,
        "same_supported_address_comparisons": comparisons,
        "interpretation": (
            "Fit pooled or initial-code lower medians on other addresses only. "
            "Compare unbounded forecasts and persistence on the same supported "
            "lanes; every native lane remains in the support denominator. "
            "Initial code is available at prediction but is not a physical device "
            "covariate or evidence of calibration or transfer across captures."
        ),
    }


def adc_elapsed_offset_transfer(groups):
    """Compare lower-median offsets with and without exact elapsed-time matching."""
    addresses_by_elapsed = Counter(elapsed for elapsed, _ in groups.values())
    offsets_by_elapsed = defaultdict(Counter)
    pooled = Counter()
    for elapsed, pairs in groups.values():
        for initial, final in pairs.values():
            offset = final - initial
            offsets_by_elapsed[elapsed][offset] += 1
            pooled[offset] += 1
    times = sorted(addresses_by_elapsed)
    position = {elapsed: i for i, elapsed in enumerate(times)}
    exact_times = list(map(Fraction, times))
    methods = ("nearest_elapsed_offset", "pooled_offset", "persistence")
    strata = ("exact_time", "interior_nearest", "interior_equidistant",
              "below_training_time_range", "above_training_time_range")
    tallies = {name: 0 for name in strata}
    totals = dict.fromkeys(methods, 0)
    comparisons = {baseline: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
                   for baseline in methods[1:]}

    def median(histogram, address_count, excluded=None):
        rank = (address_count * len(LANES) - 1) // 2
        for shift in range(-MAX_ADC_EXCURSION, MAX_ADC_EXCURSION + 1):
            rank -= histogram[shift] - (0 if excluded is None else excluded[shift])
            if rank < 0:
                return shift
        raise AssertionError("elapsed offset donor histogram does not match its roster")

    for elapsed, pairs in groups.values() if len(groups) >= 2 else ():
        held = Counter(final - initial for initial, final in pairs.values())
        i = position[elapsed]
        if addresses_by_elapsed[elapsed] > 1:
            stratum = "exact_time"
            nearest = median(offsets_by_elapsed[elapsed], addresses_by_elapsed[elapsed] - 1, held)
        else:
            if i == 0:
                stratum, donors = "below_training_time_range", [times[1]]
            elif i == len(times) - 1:
                stratum, donors = "above_training_time_range", [times[i - 1]]
            else:
                # Input can carry 30 decimal places, more than the default
                # Decimal context. Exact differences decide ties.
                below = exact_times[i] - exact_times[i - 1]
                above = exact_times[i + 1] - exact_times[i]
                if below == above:
                    stratum, donors = "interior_equidistant", times[i - 1:i + 2:2]
                else:
                    stratum = "interior_nearest"
                    donors = [times[i - 1 if below < above else i + 1]]
            histogram = offsets_by_elapsed[donors[0]]
            if len(donors) == 2:
                histogram = histogram + offsets_by_elapsed[donors[1]]
            nearest = median(histogram, sum(addresses_by_elapsed[t] for t in donors))
        tallies[stratum] += 1
        ordinary = median(pooled, len(groups) - 1, held)
        local = {key: sum(count * abs(shift - guess) for shift, count in held.items())
                 for key, guess in zip(methods, (nearest, ordinary, 0))}
        for key, value in local.items():
            totals[key] += value
        for base in comparisons:
            a, b = local[methods[0]], local[base]
            sign = "lower_error" if a < b else "higher_error" if a > b else "equal_error"
            comparisons[base][sign] += 1
    scored = sum(tallies.values())
    return {
        "scored_address_groups": scored,
        "unsupported_address_groups": len(groups) - scored,
        "scored_native_lane_pairs": scored * len(LANES),
        "address_groups_by_elapsed_support": tallies,
        "abs_error_sum_adc_codes": totals if scored else dict.fromkeys(methods),
        "nearest_elapsed_address_comparisons": comparisons,
    }


def adc_elapsed_window_offset(groups, radius, minimum):
    """Require a useful declared elapsed-time comparison before scoring."""
    radius_exact = Fraction(radius)
    ordered = sorted((Fraction(elapsed), address,
                      Counter(end - start for start, end in pairs.values()))
                     for address, (elapsed, pairs) in groups.items())
    pooled = Counter()
    for _, _, counts in ordered:
        pooled.update(counts)
    window = Counter()
    bounds = range(-MAX_ADC_EXCURSION, MAX_ADC_EXCURSION + 1)
    methods = ("elapsed_window_offset", "pooled_offset", "persistence")
    comparisons = {name: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
                   for name in methods[1:]}
    statuses = dict.fromkeys(("scored", "insufficient_inside", "no_outside"), 0)
    donor_counts = Counter()
    totals = dict.fromkeys(methods, 0)

    def median(histogram, count, held):
        rank = (count * len(LANES) - 1) // 2
        for shift in bounds:
            rank -= histogram[shift] - held[shift]
            if rank < 0:
                return shift
        raise AssertionError("elapsed window offset histogram does not match its roster")

    lo = hi = 0
    n = len(ordered)
    for elapsed, _, held in ordered:
        # Both closed window endpoints travel monotonically with elapsed.
        while hi < n and ordered[hi][0] <= elapsed + radius_exact:
            window.update(ordered[hi][2])
            hi += 1
        while ordered[lo][0] < elapsed - radius_exact:
            window.subtract(ordered[lo][2])
            lo += 1
        inside = hi - lo - 1
        outside = n - 1 - inside
        donor_counts[inside, outside] += 1
        if inside < minimum:
            statuses["insufficient_inside"] += 1
            continue
        if not outside:
            statuses["no_outside"] += 1
            continue
        statuses["scored"] += 1
        predictions = median(window, inside, held), median(pooled, n - 1, held), 0
        losses = {name: sum(count * abs(shift - prediction) for shift, count in held.items())
                  for name, prediction in zip(methods, predictions)}
        for name, loss in losses.items():
            totals[name] += loss
        for baseline, buckets in comparisons.items():
            diff = losses[methods[0]] - losses[baseline]
            buckets["lower_error" if diff < 0 else "higher_error" if diff > 0 else "equal_error"] += 1
    return {
        "radius_seconds": format(radius, "f"),
        "minimum_inside_donor_addresses": minimum,
        "minimum_outside_donor_addresses": 1,
        "address_groups_by_window_status": statuses,
        "address_groups_by_inside_outside_donor_counts": [
            {"inside": inside, "outside": outside, "address_groups": count}
            for (inside, outside), count in sorted(donor_counts.items())],
        "scored_native_lane_pairs": statuses["scored"] * len(LANES),
        "unsupported_native_lane_pairs": (n - statuses["scored"]) * len(LANES),
        "same_supported_lane_abs_error_sum_adc_codes":
            totals if statuses["scored"] else dict.fromkeys(methods),
        "elapsed_window_address_comparisons": comparisons,
    }


def adc_elapsed_past_window(groups, radius, minimum, *, matched=False):
    """Compare elapsed-local offsets with strictly shorter-duration controls.

    When matched, use the nearest outside-window addresses at identical
    donor count and refuse to split an equal-duration bucket at the cutoff.
    """
    radius_exact = Fraction(radius)
    ordered = sorted((Fraction(elapsed), address,
                      Counter(end - start for start, end in pairs.values()))
                     for address, (elapsed, pairs) in groups.items())
    pooled, window, outside_window = Counter(), Counter(), Counter()
    methods = ("past_window_offset", "pooled_shorter_offset", "persistence")
    if matched:
        methods = (methods[0], "count_matched_older_offset", *methods[1:])
        statuses = dict.fromkeys(("scored", "insufficient_local", "insufficient_older_outside",
                                  "tied_outside_cutoff"), 0)
    else:
        statuses = dict.fromkeys(("scored", "insufficient_local", "no_older_outside"), 0)
    comparisons = {name: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
                   for name in methods[1:]}
    totals = dict.fromkeys(methods, 0)

    def median(histogram, count):
        rank = (count * len(LANES) - 1) // 2
        for shift in range(-MAX_ADC_EXCURSION, MAX_ADC_EXCURSION + 1):
            rank -= histogram[shift]
            if rank < 0:
                return shift
        raise AssertionError("shorter elapsed offset histogram does not match its roster")

    lo = first = matched_start = 0
    donor_counts = Counter()
    n = len(ordered)
    while first < n:
        elapsed = ordered[first][0]
        end = first + 1
        while end < n and ordered[end][0] == elapsed:
            end += 1
        # Window is [elapsed - radius, elapsed). The entire equal-time
        # block stays out of both fit histograms until after it is scored.
        while lo < first and ordered[lo][0] < elapsed - radius_exact:
            window.subtract(ordered[lo][2])
            if matched:
                outside_window.update(ordered[lo][2])
            lo += 1
        local = first - lo
        donor_counts[local, lo] += end - first
        if matched:
            # Maintain histograms for both [lo, first) and [start, lo).
            # start = max(0, 2*lo-first) can move in either direction, but
            # its total motion is bounded by both monotone endpoints.
            start = max(0, lo - local)
            while matched_start < start:
                outside_window.subtract(ordered[matched_start][2])
                matched_start += 1
            while matched_start > start:
                matched_start -= 1
                outside_window.update(ordered[matched_start][2])
        if local < minimum:
            statuses["insufficient_local"] += end - first
        elif matched and lo < local:
            statuses["insufficient_older_outside"] += end - first
        elif matched and start and ordered[start - 1][0] == ordered[start][0]:
            statuses["tied_outside_cutoff"] += end - first
        elif not matched and lo == 0:
            statuses["no_older_outside"] += end - first
        else:
            statuses["scored"] += end - first
            predictions = median(window, local), median(pooled, first), 0
            if matched:
                predictions = (predictions[0], median(outside_window, local), *predictions[1:])
            for _, _, observed in ordered[first:end]:
                losses = {name: sum(count * abs(shift - prediction)
                                    for shift, count in observed.items())
                          for name, prediction in zip(methods, predictions)}
                for name, loss in losses.items():
                    totals[name] += loss
                for baseline, counts in comparisons.items():
                    diff = losses[methods[0]] - losses[baseline]
                    counts["lower_error" if diff < 0 else "higher_error" if diff > 0
                           else "equal_error"] += 1
        for _, _, shifts in ordered[first:end]:
            pooled.update(shifts)
            window.update(shifts)
        first = end
    scored = statuses["scored"]
    outside_requirement = ({"older_outside_donor_count": "equal_to_local",
                            "older_outside_tie_at_cutoff": "unsupported"} if matched else
                           {"minimum_older_outside_donor_addresses": 1})
    return {
        "radius_seconds": format(radius, "f"),
        "minimum_local_donor_addresses": minimum,
        **outside_requirement,
        "address_groups_by_past_window_status": statuses,
        "address_groups_by_local_outside_donor_counts": [
            {"local": local, "older_outside": outside, "address_groups": count}
            for (local, outside), count in sorted(donor_counts.items())],
        "scored_native_lane_pairs": scored * len(LANES),
        "unsupported_native_lane_pairs": (n - scored) * len(LANES),
        "same_supported_lane_abs_error_sum_adc_codes": totals if scored else dict.fromkeys(methods),
        "past_window_address_comparisons": comparisons,
    }


def adc_elapsed_bracket_offset(groups, max_side_gap):
    """Compare a bounded two-sided interpolant on whole held addresses."""
    gap = Fraction(max_side_gap)
    if gap <= 0:
        raise ValueError("ADC elapsed bracket gap must be positive")
    histograms = defaultdict(Counter)
    pooled = Counter()
    addresses = []
    for elapsed, pairs in groups.values():
        time = Fraction(elapsed)
        held = Counter(end - start for start, end in pairs.values())
        addresses.append((time, held))
        histograms[time].update(held)
        pooled.update(held)

    def median(histogram, count, excluded=None):
        rank = (count - 1) // 2
        for code in range(-MAX_ADC_EXCURSION, MAX_ADC_EXCURSION + 1):
            rank -= histogram[code] - (excluded[code] if excluded else 0)
            if rank < 0:
                return code
        raise AssertionError("elapsed bracket histogram does not match its roster")

    times = sorted(histograms)
    methods = ("bracket_interpolated_offset", "bracket_nearest_offset",
               "pooled_offset", "persistence")
    statuses = dict.fromkeys(("scored", "missing_strict_side", "side_gap_exceeds_limit"), 0)
    time_predictions = {}
    for i, time in enumerate(times):
        if i == 0 or i == len(times) - 1:
            time_predictions[time] = "missing_strict_side", None
            continue
        earlier, later = times[i - 1], times[i + 1]
        left, right = time - earlier, later - time
        if max(left, right) > gap:
            time_predictions[time] = "side_gap_exceeds_limit", None
            continue
        lh, rh = histograms[earlier], histograms[later]
        lc, rc = sum(lh.values()), sum(rh.values())
        lm, rm = median(lh, lc), median(rh, rc)
        nearest = lm if left < right else rm if right < left else median(lh + rh, lc + rc)
        interpolated = (right * lm + left * rm) / (left + right)
        time_predictions[time] = "scored", (interpolated, nearest)

    totals = {name: [] for name in methods}
    comparisons = {name: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
                   for name in methods[1:]}
    for time, held in addresses:
        status, local = time_predictions[time]
        statuses[status] += 1
        if local is None:
            continue
        predictions = (*local, median(pooled, (len(addresses) - 1) * len(LANES), held), 0)
        losses = [sum(count * abs(shift - pred) for shift, count in held.items())
                  for pred in predictions]
        for name, loss in zip(methods, losses):
            totals[name].append(float(loss))
        for name, loss in zip(methods[1:], losses[1:]):
            order = ("lower_error" if losses[0] < loss else
                     "higher_error" if losses[0] > loss else "equal_error")
            comparisons[name][order] += 1
    scored = statuses["scored"]
    lane_count = len(LANES)
    return {
        "maximum_side_gap_seconds": format(max_side_gap, "f"),
        "address_groups_by_bracket_status": statuses,
        "scored_native_lane_pairs": scored * lane_count,
        "unsupported_native_lane_pairs": (len(addresses) - scored) * lane_count,
        "same_supported_lane_abs_error_sum_adc_codes_approx":
            {name: fsum(losses) if scored else None for name, losses in totals.items()},
        "elapsed_bracket_address_comparisons_exact": comparisons,
    }


def adc_elapsed_bracket_deletion(groups, max_side_gap):
    """Stress strict elapsed brackets by deleting one other whole address."""
    gap = Fraction(max_side_gap)
    if gap <= 0:
        raise ValueError("ADC elapsed bracket gap must be positive")
    by_time = defaultdict(list)
    for elapsed, pairs in groups.values():
        by_time[Fraction(elapsed)].append(Counter(end - start for start, end in pairs.values()))
    times = sorted(by_time)

    def lower_median(ordered_histogram, count, omitted=None):
        rank = (count - 1) // 2
        for offset, n in ordered_histogram:
            rank -= n - (omitted[offset] if omitted is not None else 0)
            if rank < 0:
                return offset
        raise AssertionError("ADC elapsed bracket deletion roster mismatch")

    centers, after_delete = {}, {}
    for time, roster in by_time.items():
        histogram = Counter()
        for shifts in roster:
            histogram.update(shifts)
        count = sum(histogram.values())
        ordered = sorted(histogram.items())
        centers[time] = lower_median(ordered, count)
        if len(roster) > 1:
            medians = [lower_median(ordered, count - sum(shifts.values()), shifts)
                       for shifts in roster]
            after_delete[time] = min(medians), max(medians)

    statuses = dict.fromkeys(("no_full_bracket", "fragile_to_single_deletion",
                              "robust_invariant_prediction", "robust_variable_prediction"), 0)
    widest = None
    for i, t in enumerate(times):
        n_here = len(by_time[t])
        if i == 0 or i == len(times) - 1:
            statuses["no_full_bracket"] += n_here
            continue
        l, r = times[i - 1], times[i + 1]
        dl, dr = t - l, r - t
        if max(dl, dr) > gap:
            statuses["no_full_bracket"] += n_here
            continue
        if ((l not in after_delete and (i < 2 or t - times[i - 2] > gap)) or
                (r not in after_delete and (i + 2 >= len(times) or times[i + 2] - t > gap))):
            statuses["fragile_to_single_deletion"] += n_here
            continue

        def predict(left, right, lv, rv):
            return ((right - t) * lv + (t - left) * rv) / (right - left)

        predictions = []
        if l in after_delete:
            predictions.extend(predict(l, r, lv, centers[r]) for lv in after_delete[l])
        else:
            backup = times[i - 2]
            predictions.append(predict(backup, r, centers[backup], centers[r]))
        if r in after_delete:
            predictions.extend(predict(l, r, centers[l], rv) for rv in after_delete[r])
        else:
            backup = times[i + 2]
            predictions.append(predict(l, backup, centers[l], centers[backup]))
        # Deleting a different address (including a separate equal-time row)
        # leaves these two chosen donor times and all their offsets intact.
        if len(groups) - 1 > len(by_time[l]) + len(by_time[r]):
            predictions.append(predict(l, r, centers[l], centers[r]))
        width = max(predictions) - min(predictions)
        statuses["robust_variable_prediction" if width else "robust_invariant_prediction"] += n_here
        widest = width if widest is None else max(widest, width)

    robust = statuses["robust_invariant_prediction"] + statuses["robust_variable_prediction"]
    return {
        "maximum_side_gap_seconds": format(max_side_gap, "f"),
        "address_groups_by_single_deletion_status": statuses,
        "robust_native_lane_pairs": robust * len(LANES),
        "not_robust_native_lane_pairs": (len(groups) - robust) * len(LANES),
        "largest_single_deletion_prediction_range_adc_codes_exact":
            None if widest is None else str(widest),
    }


def adc_excursion_concentration(groups, limit):
    """Count address-level concentration above a declared per-lane code budget."""
    if type(limit) is not int or not 0 <= limit <= MAX_ADC_EXCURSION:
        raise ValueError(f"ADC excursion limit must be an integer from 0 to {MAX_ADC_EXCURSION}")
    histogram = [0] * (len(LANES) + 1)
    excess = worst = 0
    for _, pairs in groups.values():
        over = local_excess = 0
        for initial, final in pairs.values():
            distance = abs(final - initial)
            if distance > limit:
                over += 1
                local_excess += distance - limit
        histogram[over] += 1
        excess += local_excess
        worst = max(worst, local_excess)
    return {
        "declared_abs_change_limit_adc_codes": limit,
        "address_group_counts_by_exceeding_lane_count": histogram,
        "address_groups_with_any_exceedance": sum(histogram[1:]),
        "exceeding_lane_pairs": sum(i * count for i, count in enumerate(histogram)),
        "total_excess_above_limit_adc_codes": excess,
        "max_address_group_excess_above_limit_adc_codes": worst,
        "interpretation": (
            "Bin i counts complete addresses where exactly i of the 16 paired lanes "
            "changed by strictly more than the declared limit. Equality does not exceed "
            "the limit. Excess is abs(final - initial) minus the limit summed only over "
            "exceeding lanes. Counts are descriptive, do not change capture admission, and "
            "do not calibrate analog error or imply independent lanes."
        ),
    }


def adc_bank_contrast(groups, lanes):
    """Measure a fixed balanced differential on native paired integer codes."""
    if (type(lanes) is not frozenset or len(lanes) != len(LANES) // 2
            or any(type(lane) is not int or lane not in LANES for lane in lanes)):
        raise ValueError("ADC bank contrast requires eight distinct native plus lanes")
    names = ("negative", "zero", "positive")
    transitions = {a: dict.fromkeys(names, 0) for a in names}
    signed = absolute = maximum = 0
    for _, pairs in groups.values():
        sums = [0, 0]
        for lane, (initial, final) in pairs.items():
            sign = 1 if lane in lanes else -1
            sums[0] += sign * initial
            sums[1] += sign * final
        before, after = sums
        transitions[names[(before > 0) - (before < 0) + 1]][
            names[(after > 0) - (after < 0) + 1]] += 1
        movement = after - before
        signed += movement
        absolute += abs(movement)
        maximum = max(maximum, abs(movement))
    return {
        "declared_plus_lanes": sorted(lanes),
        "bank_mean_contrast_denominator": len(lanes),
        "sum_signed_movement_numerator_adc_codes": signed,
        "sum_absolute_movement_numerator_adc_codes": absolute,
        "max_absolute_movement_numerator_adc_codes": maximum,
        "address_groups_by_initial_and_final_contrast_sign": transitions,
        "interpretation": (
            "Before and after contrast each equal mean(plus lanes) minus "
            "mean(complement lanes). Each numerator divided by the shared "
            "denominator is in ADC codes. Movement is after minus before, "
            "and uniform additive changes cancel exactly. The lane groups "
            "are caller declarations; this is not analog calibration, a "
            "wiring check, or an admission criterion."
        ),
    }


def adc_bank_swap_sensitivity(groups, lanes):
    """Bound signed bank movement after at most one coherent label exchange."""
    if (type(lanes) is not frozenset or len(lanes) != len(LANES) // 2
            or any(type(lane) is not int or lane not in LANES for lane in lanes)):
        raise ValueError("ADC bank contrast requires eight distinct native plus lanes")
    complement = LANES - lanes
    sums = [0] * len(LANES)
    robust_positive = robust_negative = 0
    for _, pairs in groups.values():
        shifts = [pairs[lane][1] - pairs[lane][0] for lane in range(len(LANES))]
        for lane, shift in enumerate(shifts):
            sums[lane] += shift
        plus = [shifts[lane] for lane in lanes]
        minus = [shifts[lane] for lane in complement]
        difference = sum(plus) - sum(minus)
        # An exchange replaces plus p with minus m, and minus m with plus p.
        low = difference + min(0, 2 * (min(minus) - max(plus)))
        high = difference + max(0, 2 * (max(minus) - min(plus)))
        robust_positive += low > 0
        robust_negative += high < 0
    nominal = sum(sums[i] for i in lanes) - sum(sums[j] for j in complement)
    swaps = [nominal + 2 * (sums[j] - sums[i]) for i in lanes for j in complement]
    low, high = min(nominal, *swaps), max(nominal, *swaps)
    return {
        "bank_mean_contrast_denominator": len(lanes),
        "nominal_total_movement_numerator_adc_codes": nominal,
        "total_movement_numerator_min_including_nominal": low,
        "total_movement_numerator_max_including_nominal": high,
        "single_swap_count_by_total_movement_sign": {
            "negative": sum(x < 0 for x in swaps),
            "zero": swaps.count(0),
            "positive": sum(x > 0 for x in swaps),
        },
        "address_counts_retaining_strict_sign": {
            "negative": robust_negative,
            "positive": robust_positive,
            "neither": len(groups) - robust_negative - robust_positive,
        },
        "interpretation": (
            "Test no exchange and each exchange of one declared plus lane with one "
            "complement lane. A proposed exchange applies to both reads and all addresses. "
            "The 64 swap sign counts exclude no exchange. The extrema pertain to total "
            "bank movement, not a sum of independently worst-case addresses. Numerators "
            "divided by the denominator are in ADC codes. This is a fixed-roster label "
            "sensitivity bound, not a detected wiring error, analog calibration, or an "
            "admission gate."
        ),
    }


def adc_centered_gain_moments(pairs):
    """Return integer-scaled centered initial, change and cross moments."""
    count = len(pairs)
    x_sum = d_sum = xx = dd = xd = 0
    for initial, final in pairs.values():
        delta = final - initial
        x_sum += initial
        d_sum += delta
        xx += initial * initial
        dd += delta * delta
        xd += initial * delta
    return count * xx - x_sum * x_sum, count * dd - d_sum * d_sum, count * xd - x_sum * d_sum


def exact_fraction(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def adc_gain_signature(groups):
    """Separate within-address gain-like changes from uniform additive shifts."""
    count = len(LANES)
    x_variation = d_variation = covariation = identified_groups = 0
    for _, pairs in groups.values():
        local_x, local_d, local_cross = adc_centered_gain_moments(pairs)
        x_variation += local_x
        d_variation += local_d
        covariation += local_cross
        identified_groups += local_x > 0

    # Each moment above is count times the within-address centered moment.
    residual = (Fraction(d_variation * x_variation - covariation * covariation,
                         count * x_variation)
                if x_variation else Fraction(d_variation, count))
    return {
        "nonflat_initial_address_groups": identified_groups,
        "centered_change_per_initial_code": (exact_fraction(Fraction(covariation, x_variation))
                                             if x_variation else None),
        "centered_change_square_sum_adc_codes_squared": exact_fraction(Fraction(d_variation, count)),
        "residual_square_sum_after_common_slope_adc_codes_squared": exact_fraction(residual),
        "interpretation": (
            "Subtract each address's mean initial code and mean change before pooling "
            "all lanes. The slope is the exact descriptive change per initial code "
            "(negative indicates compression-like movement) and is null when all "
            "initial profiles are flat. Residual variation remains after fitting one "
            "common slope; for flat profiles all centered change remains. Fractions "
            "are exact. This retrospective association does not verify analog gain, "
            "calibration, causation, or transfer to another address or chip."
        ),
    }


def adc_centered_gain_transfer(groups):
    """Compare exact squared losses on complete held addresses."""
    width = len(LANES)
    summaries = []
    for _, pairs in groups.values():
        spread, _, cross = adc_centered_gain_moments(pairs)
        shift = sum(after - before for before, after in pairs.values())
        summaries.append((spread, cross, shift))
    spread, cross, shifts = map(sum, zip(*summaries)) if summaries else (0, 0, 0)
    training_count = (len(summaries) - 1) * width
    outcomes = ("lower_error", "equal_error", "higher_error")
    comparisons = {key: dict.fromkeys(outcomes, 0) for key in (
        "centered_gain_vs_additive_offset", "centered_gain_vs_persistence",
        "additive_offset_vs_persistence")}
    scored = flat = 0
    for (_, pairs), (held_spread, held_cross, held_shift) in zip(groups.values(), summaries):
        denominator = spread - held_spread
        if denominator == 0:
            continue
        slope_numerator = cross - held_cross
        initial_sum = sum(before for before, _ in pairs.values())
        # One common integer scale for three losses at this held address.
        # No cross-address addition of different rational denominators.
        scale = training_count * denominator * width
        offset = (shifts - held_shift) * denominator * width
        persistence = additive = gain = 0
        for before, after in pairs.values():
            change = (after - before) * scale
            persistence += change ** 2
            additive += (change - offset) ** 2
            correction = slope_numerator * (width * before - initial_sum) * training_count
            gain += (change - offset - correction) ** 2
        scored += 1
        flat += held_spread == 0
        for key, (candidate, reference) in zip(comparisons, (
                (gain, additive), (gain, persistence), (additive, persistence))):
            comparisons[key][outcomes[1 + (candidate > reference) - (candidate < reference)]] += 1
    return {
        "scored_address_groups": scored,
        "unsupported_no_fit_initial_variation": len(summaries) - scored,
        "scored_flat_initial_address_groups": flat,
        "scored_native_lane_pairs": scored * width,
        "same_supported_address_squared_error_comparisons": comparisons,
        "interpretation": (
            "Fit a within-address centered least-squares gain and an ordinary mean offset "
            "using other addresses only. Apply the fitted gain to held starting codes centered "
            "at their own initial mean and add the fitted mean offset. Compare against that "
            "same offset alone and persistence using exact squared losses on the same lanes. "
            "No held final code affects a forecast. Unsupported addresses are not scored. "
            "Predictions are not clipped; this is not a physical gain or cross-chip claim."
        ),
    }


def adc_gain_deletion(groups):
    """Bound the same pooled gain-like slope after deleting each complete address."""
    total_spread = total_cross = 0
    for _, pairs in groups.values():
        spread, _, cross = adc_centered_gain_moments(pairs)
        total_spread += spread
        total_cross += cross

    signs = dict.fromkeys(("negative", "zero", "positive", "undefined"), 0)
    low = high = None
    # Centering is strictly local. Removing an address subtracts its moments;
    # don't refit every address subset or allocate a quadratic design matrix.
    for _, pairs in groups.values():
        spread, _, cross = adc_centered_gain_moments(pairs)
        den, num = total_spread - spread, total_cross - cross
        if not den:
            signs["undefined"] += 1
            continue
        signs["positive" if num > 0 else "negative" if num < 0 else "zero"] += 1
        if low is None or num * low[1] < low[0] * den:
            low = num, den
        if high is None or num * high[1] > high[0] * den:
            high = num, den

    return {
        "full_centered_change_per_initial_code": (
            exact_fraction(Fraction(total_cross, total_spread)) if total_spread else None
        ),
        "whole_address_deletions": len(groups),
        "whole_address_deletion_slope_counts": signs,
        "min_defined_deletion_slope": exact_fraction(Fraction(*low)) if low is not None else None,
        "max_defined_deletion_slope": exact_fraction(Fraction(*high)) if high is not None else None,
        "strict_sign_survives_every_whole_address_deletion": (
            (total_cross > 0 and signs["positive"] == len(groups))
            or (total_cross < 0 and signs["negative"] == len(groups))
        ),
        "interpretation": (
            "Recompute the within-address centered pooled slope after excluding all lanes "
            "at each single address. Undefined deletions, including deletion of the only "
            "informative address, are counted separately and omitted from exact extrema. "
            "The strict sign flag requires a nonzero full slope and every deletion to "
            "have a defined slope of that sign. This is a within-capture sensitivity check, "
            "not a confidence interval, analog gain calibration, or transfer test."
        ),
    }



def audit(path, seen_files, seen_payloads, seen_observables, expected_address_range=None,
          expected_addresses=None, *, reuse_audit=None, relabel_audit=None, lane_audit=None,
          diagnose_common_mode=False, diagnose_code_boundaries=False,
          diagnose_ordinal_stability=False, diagnose_offset_transfer=False,
          adc_excursion_limit=None, adc_bank_plus_lanes=None, diagnose_gain_signature=False,
          diagnose_gain_deletion=False, diagnose_bank_swap=False, diagnose_threshold_flow=False,
          adc_bottleneck_limit=None, diagnose_offset_projection=False,
          adc_offset_embargo_radius=None, adc_initial_code_min_fit_addresses=None, diagnose_centered_gain_transfer=False,
          diagnose_elapsed_offset_transfer=False, adc_elapsed_window=None,
          adc_elapsed_bracket_gap=None, adc_elapsed_bracket_deletion_check=False,
          adc_past_window=None, adc_past_matched_check=False, chip_id=None):
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                           | getattr(os, "O_BINARY", 0)), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("capture must be a regular file")
        physical_file = info.st_dev, info.st_ino
        if physical_file in seen_files:
            raise ValueError("same input file assigned to multiple capture/chip identities")
        seen_files.add(physical_file)
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("capture exceeds byte limit")
    digest = hashlib.sha256(raw).digest()
    if digest in seen_payloads:
        raise ValueError("byte-identical capture payloads cannot support separate capture/chip identities")
    seen_payloads.add(digest)
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if len(set(header)) != len(header) or not set(FIELDS).issubset(header):
        raise ValueError("capture requires distinct header fields including all six native columns")
    indices = tuple(header.index(name) for name in FIELDS)
    groups = {}
    for row in reader:
        if len(row) != len(header):
            raise ValueError("capture row column count differs from header")
        address, lane, nominal, elapsed, initial, final = (row[i] for i in indices)
        addr, lane, timepoint, initial, final = map(checked_integer, (address, lane, nominal, initial, final))
        if lane not in LANES or timepoint != 1 or not (MIN_ADC_CODE <= initial <= MAX_ADC_CODE and
                                                     MIN_ADC_CODE <= final <= MAX_ADC_CODE):
            raise ValueError("capture requires lanes 0–15, nominal timepoint 1 and ADC codes 2–64")
        if not DECIMAL.fullmatch(elapsed) or not Decimal("0.98") < Decimal(elapsed) < Decimal("1.02"):
            raise ValueError("shared elapsed time must be a decimal strictly between 0.98 and 1.02 seconds")
        elapsed = Decimal(elapsed)
        shared, pairs = groups.setdefault(addr, (elapsed, {}))
        if lane in pairs:
            raise ValueError("duplicate native address/lane assignment")
        if shared != elapsed:
            raise ValueError("lanes at an address do not share one elapsed time")
        pairs[lane] = (initial, final)
    if not groups or any(pairs.keys() != LANES for _, pairs in groups.values()):
        raise ValueError("capture requires nonempty complete 16-lane address groups")
    if expected_address_range is not None:
        low, high = expected_address_range
        # Distinct dictionary keys and exact inclusive span establish support
        # without materializing the whole expected range.
        if len(groups) != high - low + 1 or min(groups) != low or max(groups) != high:
            raise ValueError("capture does not exactly match the frozen address range")
    if expected_addresses is not None and groups.keys() != expected_addresses:
        raise ValueError("capture does not match its frozen sparse address plan")
    semantics = observable_fingerprint(groups)
    if semantics in seen_observables:
        raise ValueError("identical required capture observables cannot support separate capture/chip identities")
    seen_observables.add(semantics)
    if reuse_audit is not None:
        reuse_audit.observe(groups)
    if relabel_audit is not None:
        relabel_audit.observe(groups, chip_id)
    if lane_audit is not None:
        lane_audit.observe(groups, chip_id)
    report = {
        "complete_address_groups": len(groups),
        "native_paired_rows": len(groups) * len(LANES),
        "same_row_persistence_abs_error_sum_adc_codes": sum(
            abs(initial - final) for _, pairs in groups.values() for initial, final in pairs.values()
        ),
    }
    if diagnose_common_mode:
        report["adc_common_mode"] = adc_common_mode(groups)
    if diagnose_code_boundaries:
        report["adc_code_boundary_transitions"] = adc_code_boundary_transitions(groups)
    if diagnose_threshold_flow:
        report["adc_threshold_flow"] = adc_threshold_flow(groups)
    if adc_bottleneck_limit is not None:
        report["adc_bottleneck_sensitivity"] = adc_bottleneck_sensitivity(groups, adc_bottleneck_limit)
    if diagnose_ordinal_stability:
        report["adc_ordinal_stability"] = adc_ordinal_stability(groups)
    if diagnose_offset_transfer or diagnose_offset_projection:
        report["adc_offset_transfer"] = adc_offset_transfer(
            groups, diagnose_projection=diagnose_offset_projection)
    if adc_offset_embargo_radius is not None:
        report["adc_offset_embargo"] = adc_offset_embargo(groups, adc_offset_embargo_radius)
    if adc_initial_code_min_fit_addresses is not None:
        report["adc_initial_code_offset"] = adc_initial_code_offset(
            groups, adc_initial_code_min_fit_addresses)
    if adc_excursion_limit is not None:
        report["adc_excursion_concentration"] = adc_excursion_concentration(groups, adc_excursion_limit)
    if adc_bank_plus_lanes is not None:
        report["adc_bank_contrast"] = adc_bank_contrast(groups, adc_bank_plus_lanes)
    if diagnose_bank_swap:
        report["adc_bank_swap_sensitivity"] = adc_bank_swap_sensitivity(groups, adc_bank_plus_lanes)
    if diagnose_gain_signature:
        report["adc_gain_signature"] = adc_gain_signature(groups)
    if diagnose_gain_deletion:
        report["adc_gain_deletion"] = adc_gain_deletion(groups)
    if diagnose_centered_gain_transfer:
        report["adc_centered_gain_transfer"] = adc_centered_gain_transfer(groups)
    if diagnose_elapsed_offset_transfer:
        report["adc_elapsed_offset_transfer"] = adc_elapsed_offset_transfer(groups)
    if adc_elapsed_window is not None:
        report["adc_elapsed_window_offset"] = adc_elapsed_window_offset(groups, *adc_elapsed_window)
    if adc_past_window is not None:
        report["adc_elapsed_past_window"] = adc_elapsed_past_window(groups, *adc_past_window)
    if adc_past_matched_check:
        if adc_past_window is None:
            raise ValueError("matched ADC past window requires a radius and minimum local count")
        report["adc_elapsed_past_matched"] = adc_elapsed_past_window(groups, *adc_past_window, matched=True)
    if adc_elapsed_bracket_gap is not None:
        report["adc_elapsed_bracket_offset"] = adc_elapsed_bracket_offset(groups, adc_elapsed_bracket_gap)
    if adc_elapsed_bracket_deletion_check:
        if adc_elapsed_bracket_gap is None:
            raise ValueError("ADC elapsed bracket deletion requires a maximum side gap")
        report["adc_elapsed_bracket_deletion"] = adc_elapsed_bracket_deletion(
            groups, adc_elapsed_bracket_gap)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="append", nargs=3, required=True, metavar=("CAPTURE_ID", "CHIP_ID", "CSV"))
    expected_group = parser.add_mutually_exclusive_group()
    expected_group.add_argument("--expected-address-range", nargs=2, metavar=("FIRST", "LAST"),
                        help="require exactly this predeclared inclusive contiguous range in every capture")
    expected_group.add_argument("--expected-addresses", action="append", nargs=3,
                                metavar=("CAPTURE_ID", "CHIP_ID", "ADDR,ADDR,..."),
                                help="exact independently declared sparse addresses, one option per capture")
    parser.add_argument("--diagnose-adc-profile-reuse", action="store_true",
                        help="count exact lane-paired ADC repetitions at shared native addresses, ignoring time")
    parser.add_argument("--diagnose-adc-address-relabel", action="store_true",
                        help="count exact ordered ADC profile matches at different addresses across captures")
    parser.add_argument("--diagnose-adc-lane-permutation", action="store_true",
                        help="compare ordered and lane-permuted pairs across different captures and addresses")
    parser.add_argument("--diagnose-adc-common-mode", action="store_true",
                        help="report signed lane changes and retrospective per-address median-offset L1 residuals")
    parser.add_argument("--diagnose-adc-code-boundaries", action="store_true",
                        help="partition pairs and persistence error by accepted starting and ending code regions")
    parser.add_argument("--diagnose-adc-threshold-flow", action="store_true",
                        help="separate minimum marginal code movement from opposed matched-lane crossings")
    parser.add_argument("--adc-bottleneck-limit", metavar="CODES",
                        help="audit worst-lane ADC movement under unknown within-address pairing: "
                             f"strict integer threshold (0–{MAX_ADC_EXCURSION})")
    parser.add_argument("--diagnose-adc-ordinal-stability", action="store_true",
                        help="count within-address lane order preservation, strict inversions and tie transitions")
    parser.add_argument("--diagnose-adc-offset-transfer", action="store_true",
                        help="compare address-held-out lane offsets, pooled offsets and persistence")
    parser.add_argument("--diagnose-adc-offset-projection", action="store_true",
                        help="also compare address-held-out ADC offsets after projecting predictions "
                             "onto accepted codes (implies --diagnose-adc-offset-transfer)")
    parser.add_argument("--adc-offset-embargo-radius", metavar="DISTANCE",
                        help="score offset transfer after excluding all addresses within an "
                             "inclusive numerical distance of each held address")
    parser.add_argument("--adc-initial-code-min-fit-addresses", metavar="MIN_ADDRESSES",
                        help="compare starting-code-conditioned offset forecasts only on lanes "
                             "with this many distinct other addresses for their exact ADC code")
    parser.add_argument("--adc-excursion-limit", metavar="CODES",
                        help="count address-level concentration of absolute ADC changes strictly over "
                             f"this declared integer code limit (0–{MAX_ADC_EXCURSION})")
    parser.add_argument("--adc-bank-plus-lanes", metavar="L0,L1,...,L7",
                        help="report fixed 8-vs-8 differential; supply eight distinct plus lanes 0–15")
    parser.add_argument("--diagnose-adc-gain-signature", action="store_true",
                        help="describe exact pooled code-dependent gain after centering each address")
    parser.add_argument("--diagnose-adc-gain-deletion", action="store_true",
                        help="bound exact gain-like slopes after each whole-address deletion")
    parser.add_argument("--diagnose-adc-bank-swap", action="store_true",
                        help="bound fixed-bank movement under one coherent lane exchange; requires --adc-bank-plus-lanes")
    parser.add_argument("--diagnose-adc-centered-gain-transfer", action="store_true",
                        help="test gain plus offset versus offset and persistence on held addresses")
    parser.add_argument("--diagnose-adc-elapsed-offset-transfer", action="store_true",
                        help="compare nearest elapsed-time, pooled and persistence offsets on held addresses")
    parser.add_argument("--adc-elapsed-window-offset", nargs=2,
                        metavar=("RADIUS_SECONDS", "MIN_ADDRESSES"),
                        help="compare window-local and pooled offsets only where the held address "
                             "has enough donors in the fixed closed elapsed-time window and at least one outside")
    parser.add_argument("--adc-elapsed-past-window", nargs=2,
                        metavar=("RADIUS_SECONDS", "MIN_ADDRESSES"),
                        help="require strictly shorter elapsed-time donors for both fits; "
                             "compare a closed lower window with all shorter durations")
    parser.add_argument("--diagnose-adc-elapsed-past-matched", action="store_true",
                        help="compare with the same number of nearest older outside donors; "
                             "requires --adc-elapsed-past-window")
    parser.add_argument("--adc-elapsed-bracket-offset", metavar="MAX_SIDE_GAP_SECONDS",
                        help="score interpolation only with strictly earlier and later donor times "
                             "inside an exact, closed maximum gap on both sides")
    parser.add_argument("--diagnose-adc-elapsed-bracket-deletion", action="store_true",
                        help="stress strict bracket support and predictions under one whole donor deletion")
    args = parser.parse_args()
    if args.diagnose_adc_elapsed_past_matched and args.adc_elapsed_past_window is None:
        parser.error("--diagnose-adc-elapsed-past-matched requires --adc-elapsed-past-window")
    if args.diagnose_adc_elapsed_bracket_deletion and args.adc_elapsed_bracket_offset is None:
        parser.error("--diagnose-adc-elapsed-bracket-deletion requires --adc-elapsed-bracket-offset")
    if args.diagnose_adc_bank_swap and args.adc_bank_plus_lanes is None:
        parser.error("--diagnose-adc-bank-swap requires --adc-bank-plus-lanes")
    embargo_radius = None
    if args.adc_offset_embargo_radius is not None:
        token = args.adc_offset_embargo_radius
        if not INTEGER.fullmatch(token):
            parser.error("ADC offset embargo radius must be an unsigned native address distance")
        embargo_radius = int(token)
    initial_code_minimum = None
    if args.adc_initial_code_min_fit_addresses is not None:
        token = args.adc_initial_code_min_fit_addresses
        if not INTEGER.fullmatch(token) or int(token) == 0:
            parser.error("minimum initial-code fit addresses must be positive")
        initial_code_minimum = int(token)
    elapsed_window = None
    if args.adc_elapsed_window_offset is not None:
        radius, minimum = args.adc_elapsed_window_offset
        if not DECIMAL.fullmatch(radius):
            parser.error("ADC elapsed window radius must be an unsigned decimal in seconds")
        if not INTEGER.fullmatch(minimum) or int(minimum) < 1:
            parser.error("ADC elapsed window requires a positive minimum inside donor count")
        elapsed_window = Decimal(radius), int(minimum)
    past_window = None
    if args.adc_elapsed_past_window is not None:
        radius, minimum = args.adc_elapsed_past_window
        if not DECIMAL.fullmatch(radius) or Decimal(radius) <= 0:
            parser.error("ADC elapsed past window radius must be a positive decimal in seconds")
        if not INTEGER.fullmatch(minimum) or int(minimum) < 1:
            parser.error("ADC elapsed past window requires a positive local donor minimum")
        past_window = Decimal(radius), int(minimum)
    bracket_gap = None
    if args.adc_elapsed_bracket_offset is not None:
        token = args.adc_elapsed_bracket_offset
        if not DECIMAL.fullmatch(token) or Decimal(token) <= 0:
            parser.error("ADC elapsed bracket gap must be a positive decimal in seconds")
        bracket_gap = Decimal(token)
    plus = None
    if args.adc_bank_plus_lanes is not None:
        tokens = args.adc_bank_plus_lanes.split(",")
        if (len(tokens) != len(LANES) // 2
                or any(len(token) > 2 or not INTEGER.fullmatch(token) for token in tokens)):
            parser.error("ADC bank contrast requires eight distinct native plus lanes")
        plus = frozenset(map(int, tokens))
        if len(plus) != len(LANES) // 2 or not plus <= LANES:
            parser.error("ADC bank contrast requires eight distinct native plus lanes")
    excursion_limit = None
    if args.adc_excursion_limit is not None:
        token = args.adc_excursion_limit
        if not INTEGER.fullmatch(token) or int(token) > MAX_ADC_EXCURSION:
            parser.error(f"ADC excursion limit must be an integer from 0 to {MAX_ADC_EXCURSION}")
        excursion_limit = int(token)
    bottleneck_limit = None
    if args.adc_bottleneck_limit is not None:
        token = args.adc_bottleneck_limit
        if not INTEGER.fullmatch(token) or int(token) > MAX_ADC_EXCURSION:
            parser.error(f"ADC bottleneck limit must be an integer from 0 to {MAX_ADC_EXCURSION}")
        bottleneck_limit = int(token)
    reuse = ADCProfileReuse() if args.diagnose_adc_profile_reuse else None
    relabel = ADCAddressRelabel() if (args.diagnose_adc_address_relabel
                                      or args.diagnose_adc_lane_permutation) else None
    lane_audit = ADCAddressRelabel(paired_code_multiset) if args.diagnose_adc_lane_permutation else None
    expected = None
    if args.expected_address_range is not None:
        first, last = args.expected_address_range
        if not INTEGER.fullmatch(first) or not INTEGER.fullmatch(last) or int(first) > int(last):
            parser.error("expected address range requires two ordered unsigned native addresses")
        expected = int(first), int(last)
    try:
        plans = planned_addresses(args.expected_addresses)
        if plans and plans.keys() != {(capture, chip) for capture, chip, _ in args.capture}:
            raise ValueError("sparse address plans must cover exactly the requested capture/chip identities")
        seen = set()
        files = set()
        payloads = set()
        observables = set()
        reports = []
        for capture_id, chip_id, filename in args.capture:
            if not CAPTURE_ID.fullmatch(capture_id) or not CAPTURE_ID.fullmatch(chip_id):
                raise ValueError("invalid capture or chip identity")
            key = capture_id, chip_id
            if key in seen:
                raise ValueError("duplicate capture/chip identity")
            seen.add(key)
            reports.append({"capture_id": capture_id, "chip_id": chip_id,
                            **audit(Path(filename), files, payloads, observables, expected, plans.get(key),
                                    reuse_audit=reuse, relabel_audit=relabel, lane_audit=lane_audit,
                                    diagnose_common_mode=args.diagnose_adc_common_mode,
                                    diagnose_code_boundaries=args.diagnose_adc_code_boundaries,
                                    diagnose_ordinal_stability=args.diagnose_adc_ordinal_stability,
                                    diagnose_offset_transfer=args.diagnose_adc_offset_transfer,
                                    adc_excursion_limit=excursion_limit, adc_bank_plus_lanes=plus,
                                    diagnose_gain_signature=args.diagnose_adc_gain_signature,
                                    diagnose_gain_deletion=args.diagnose_adc_gain_deletion,
                                    diagnose_bank_swap=args.diagnose_adc_bank_swap,
                                    diagnose_threshold_flow=args.diagnose_adc_threshold_flow,
                                    adc_bottleneck_limit=bottleneck_limit,
                                    diagnose_offset_projection=args.diagnose_adc_offset_projection,
                                    adc_offset_embargo_radius=embargo_radius,
                                    adc_initial_code_min_fit_addresses=initial_code_minimum,
                                    diagnose_centered_gain_transfer=args.diagnose_adc_centered_gain_transfer,
                                    diagnose_elapsed_offset_transfer=args.diagnose_adc_elapsed_offset_transfer,
                                    adc_elapsed_window=elapsed_window,
                                    adc_past_window=past_window,
                                    adc_past_matched_check=args.diagnose_adc_elapsed_past_matched,
                                    adc_elapsed_bracket_gap=bracket_gap,
                                    adc_elapsed_bracket_deletion_check=args.diagnose_adc_elapsed_bracket_deletion,
                                    chip_id=chip_id)})
    except (OSError, UnicodeError, csv.Error):
        parser.exit(2, "error: capture could not be read as UTF-8 CSV\n")
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    report = {
        "schema": "clotho.rram_two_read_capture_preflight.v1",
        "captures": reports,
        "scope": "paired ADC codes at a nominal one-second timepoint; elapsed time shared by address",
        "physical_capture_independence_verified": False,
        "verified_nominal_zero_timestamp": False,
        "native_100ks_endpoint": False,
        "retention_gate_eligible": False,
    }
    if expected is not None:
        report["matched_declared_address_range"] = list(expected)
    if reuse is not None:
        report["adc_profile_reuse"] = reuse.report()
    ordered_report = relabel.report() if relabel is not None else None
    if args.diagnose_adc_address_relabel:
        report["adc_address_relabel"] = ordered_report
    if lane_audit is not None:
        report["adc_lane_permutation"] = lane_permutation_report(ordered_report, lane_audit.report())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
