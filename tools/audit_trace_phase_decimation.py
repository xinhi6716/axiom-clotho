#!/usr/bin/env python3
"""Audit endpoint-preserving digital thinning of a pinned ordered I–V CSV.

Each phase is a deterministic subset of one recorded trace, not a hardware
sampling intervention or an independent repeat. Integral is signed trapezoidal
I dV in A·V along the recorded path (including reversals), not energy. Peaks
refer only to already recorded values and cannot bound hidden analog peaks.
An optional frozen time-gap cap withholds trapezoidal path scores rather
than joining samples across unsupported spans. Discrete peaks remain valid
within each recorded subset; the gap cap is a declared interpolation policy.
An independent frozen voltage-step cap bounds the absolute voltage span of
each adjacent chord. A fast monotone sweep can meet the time cap but skip
too much voltage to justify scoring. Both caps report the earliest maximizing
chord by original one-based data-record ordinals, even when another gate
takes precedence. Neither cap bounds hidden analog paths.
An optional frozen voltage-turn policy also withholds path scores when thinning
removes every recorded sample of an observed reversal (including flat extrema).
Preserving voltage turns does not imply current or hidden analog fidelity.
An optional stricter frozen voltage-turn-edge policy requires both recorded
bounds of each flat turning run (one record for a pointed turn). Keeping only
a plateau midpoint keeps the level but not its recorded arrival and departure.
This policy preserves recorded boundary timestamps, not continuous dwell.
An optional voltage-hold-edge policy extends this gate to every recorded
flat-voltage run of two or more samples, including monotone or endpoint
holds. Dropping an edge can relocate recorded current change from the
zero-voltage-span hold to an adjacent nonzero-voltage chord.
An optional current-crossing policy preserves the consecutive nonzero
flanks of each recorded polarity change and both edges of any intervening
exact-zero run. Zero touches with equal-sign flanks and unflanked endpoint
zeros are not crossings. Nothing infers an analog root or a noise threshold.
An optional frozen list of required interior record ordinals prevents scoring
a chord that skips a declared path boundary even in a monotone sweep. Ordinals
are one-based CSV data-record positions, not physical line numbers or triggers.
External evidence is required to map a real event to a record; no samples are
added and no acquisition, continuity, or waveform claim follows.
Optional frozen report_local_area_distortion compares each retained chord with
the recorded path between the same endpoints. The sum and maximum of absolute
chord errors diagnose cross-chord cancellation even when net error is zero.
The comparison inherits the same gap and turn qualification; it does not
detect cancellation within a source segment or bound a continuous waveform.
Optional frozen report_local_area_variation compares absolute chord terms
with the sum of absolute recorded terms over the same spans. The sum and
maximum of those absolute differences diagnose loss of opposing recorded
terms inside a chord even if both signed diagnostics agree with the source.
This is discrete trapezoid arithmetic, not continuous absolute integration.
Optional frozen report_piecewise_linear_absolute_area instead splits a chord
at its linearly interpolated current zero before integrating |I| |dV|.
It reports absolute area and recovery error for the polygonal trace model,
plus non-canceling local error and the earliest worst retained chord.
Positive and negative current contributions are reported as separate
nonnegative areas weighted by absolute voltage travel; signed path area
may hide their redistribution on a voltage reversal. This is not a model
of the unknown analog signal or dissipated energy. For opposite current
signs, one signed trapezoid can be zero while this area is positive.
Highly heterogeneous zero-crossing denominators may exceed the exact rational
work limit; such an audit is rejected, never rounded or partly scored.
Optional frozen report_time_charge integrates the recorded piecewise-linear
current model over elapsed time rather than voltage travel. It contrasts
positive charge, negative charge magnitude and net charge (A·s) across
qualified phases; it does not infer unrecorded analog behavior or energy.
Optional frozen report_local_time_charge_distortion compares positive and
negative charge on each retained time chord against the recorded polygon
restricted to the same span. Summed absolute polarity errors can reveal
redistribution despite identical total positive, negative and net charge.
It inherits all existing path gates and does not establish analog timing.
An optional current_dwell_threshold_band_a closed range reports sharp infimum
and supremum of strict-dwell differences under the SAME threshold for both
reconstructions. A plateau may make a bound a one-sided limit, not attained.
A separate exact zero test respects plateau jumps and supplies a shared
threshold witness only when the dwell difference can actually equal zero.
The range uses the frozen elapsed window when supplied; no extrapolation.
An optional current_dwell_window_elapsed_s pair is a frozen, positive-length
elapsed interval from the first recorded timestamp. Compare only the strict
above-threshold time within that common interval, clipping exact crossing
segments; never extrapolate or change global reconstruction qualification.

Optional frozen current_dwell_threshold_a reports exact elapsed time strictly
above a signed current threshold on the recorded and retained time
polygons over their common endpoint span. A threshold-equal plateau earns
zero time; isolated crossings contribute no duration. This describes
reconstructed traces, not true physical dwell or a switching decision.
The temporal centroid averages elapsed times on the strict superlevel
set relative to the common first timestamp, not current amplitudes.
It is undefined for zero reconstructed dwell.
It also counts connected strict-above-threshold episodes on that span.
A single touch at threshold separates episodes, even at unchanged dwell.
It also reports the first/last envelope in the recorded time coordinates:
exact infimum/supremum of the strict set, whether each belongs to the set,
and retained-minus-full shifts when both envelopes exist. This is not a
continuous exposure interval if there are several episodes. Empty strict
sets differ from held support; no boundary is extrapolated past a sample.
Optional frozen report_omitted_current_residual evaluates linear time chords
only at omitted recorded timestamps. It reports the maximum absolute current
error and earliest one-based record attaining a nonzero maximum. This is an
observed-point diagnostic, not a bound on hidden excursions. A separate
positive frozen residual cap can withhold path scores when that diagnostic
exceeds the cap. The diagnostic and measured peak remain available on such
a rejected phase; phases independently held for unsupported chords have no
residual score. An optional omitted-voltage residual cap independently checks
recorded bias at the same omitted timestamps: even unchanged I dV and
current residual do not imply preserved bias timing. The largest residual
has a replayable recorded chord witness. This does not bound analog voltage
between timestamps.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import re

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_weighted_mean_power import unique_pairs
else:
    from audit_trace_split_digests import read_bounded
    from audit_weighted_mean_power import unique_pairs

SHA = re.compile(r"[0-9a-f]{64}")
DECIMAL = re.compile(r"[+-]?(?:[0-9]{1,22}(?:\.[0-9]{0,22})?|\.[0-9]{1,22})(?:[eE][+-]?[0-9]{1,2})?")
HEADERS = (("time_s", "voltage_v", "current_a"), ("t (s)", "V (V)", "I (A)"))
MAX_ROWS = 10_000
MAX_FACTOR = 64
MAX_FACTORS = 12
MAX_LINEAR_ABSOLUTE_AREA_BITS = 4096
MAX_THRESHOLD_BAND_WORK = 120_000


def parse_trace(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(reader, [])) not in HEADERS:
        raise ValueError("expected explicit time(s), voltage(V), current(A) CSV header")
    rows = []
    for fields in reader:
        if len(rows) == MAX_ROWS or len(fields) != 3:
            raise ValueError("too many samples or invalid CSV row width")
        if not all(DECIMAL.fullmatch(field) for field in fields):
            raise ValueError("expected bounded finite decimal sample fields")
        row = tuple(map(Fraction, fields))
        if rows and row[0] <= rows[-1][0]:
            raise ValueError("timestamps must strictly increase in recorded order")
        rows.append(row)
    if len(rows) < 3:
        raise ValueError("provide at least three records to audit thinning")
    return rows


def _trapezoid(left, right):
    return (left[2] + right[2]) * (right[1] - left[1]) / 2


def _bounded_linear_area(value):
    # Zero-crossing division introduces arbitrary rational denominators.
    # Bound exact accumulation, never round or certify a partial area.
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > MAX_LINEAR_ABSOLUTE_AREA_BITS:
        raise ValueError("piecewise linear integral exceeds exact rational work limit")
    return value


def _piecewise_polarity_chord(left, right, axis=1):
    x, y = left[2], right[2]
    width = abs(right[axis] - left[axis])
    if x * y < 0:
        denominator = 2 * (abs(x) + abs(y))
        return width * max(x, y)**2 / denominator, width * min(x, y)**2 / denominator
    signed = width * (x + y) / 2
    return max(signed, Fraction(0)), max(-signed, Fraction(0))


def _add_polarities(total, parts):
    return tuple(_bounded_linear_area(a + b) for a, b in zip(total, parts))


def _polarity_strings(pair):
    return ({name: str(value) for name, value in zip(("positive", "negative"), pair)}
            if pair is not None else None)


def _threshold_dwell_centroid(rows, threshold, window=None):
    # Offset within the common observed span, not the timestamp epoch.
    origin = rows[0][0]
    total = moment = Fraction(0)
    for left, right in zip(rows, rows[1:]):
        x, y = left[2] - threshold, right[2] - threshold
        if max(x, y) <= 0:
            continue
        a, b = left[0] - origin, right[0] - origin
        if x < 0:
            a += (b - a) * (-x) / (y - x)
        elif y < 0:
            b = a + (b - a) * x / (x - y)
        if window is not None:
            a, b = max(a, window[0]), min(b, window[1])
            if a >= b:
                continue
        duration = b - a
        total = _bounded_linear_area(total + duration)
        moment = _bounded_linear_area(moment + duration * (a + b) / 2)
    return total, _bounded_linear_area(moment / total) if total else None


def _window_threshold_dwell(rows, threshold, window, supported):
    if not supported:
        return {"status": "HOLD_UNQUALIFIED_RECONSTRUCTION", "dwell_s": None}
    if window[1] > rows[-1][0] - rows[0][0]:
        return {"status": "HOLD_WINDOW_OUTSIDE_RECORDED_SPAN", "dwell_s": None}
    dwell, _ = _threshold_dwell_centroid(rows, threshold, window)
    return {"status": "QUALIFIED", "dwell_s": str(dwell)}


def _dwell_band_delta(full, thin, band, window):
    """Exact bounds and zero attainability for a common strict threshold."""
    events = {h: [Fraction(0), Fraction(0)] for h in band}
    # A nonflat segment changes dwell linearly between its endpoint currents.
    # A flat segment drops at its own current: strict superlevel is right-continuous.
    for rows, sign in ((full,-1),(thin,1)):
        origin = rows[0][0]
        for left,right in zip(rows,rows[1:]):
            a,b = left[0]-origin,right[0]-origin
            u,v = (max(a,window[0]),min(b,window[1])) if window is not None else (a,b)
            if u >= v:
                continue
            slope = (right[2]-left[2])/(b-a)
            x,y = sorted((left[2]+slope*(u-a),left[2]+slope*(v-a)))
            if x == y:
                node = events.setdefault(x,[Fraction(0),Fraction(0)])
                node[1] = _bounded_linear_area(node[1]-sign*(v-u))
            else:
                q = sign*(v-u)/(y-x)
                for h,d in ((x,-q),(y,q)):
                    node = events.setdefault(h,[Fraction(0),Fraction(0)])
                    node[0] = _bounded_linear_area(node[0]+d)
    out = []
    delta = slope = Fraction(0)
    prev = min(events)
    zero = None
    support = []
    zero_arithmetic_hold = False

    def add_zero(lo, hi, left, right):
        # Sweep order supplies disjoint pieces. Merge only when a common
        # boundary belongs to at least one of them, not across a missing point.
        if support and support[-1][1] == lo and (support[-1][3] or left):
            lo, _, left, _ = support.pop()
        support.append((lo, hi, left, right))
    for h,(ds,jump) in sorted(events.items()):
        if h > band[1]:
            break
        before = delta
        delta = _bounded_linear_area(delta+slope*(h-prev))
        if band[0] < h:
            out.append((delta,h,"LEFT_LIMIT"))
            if band[0] <= prev < h:
                # The open cell excludes the current breakpoint, whose
                # exact value can jump away from its left limit.
                if before == delta == 0:
                    add_zero(prev,h,False,False)
                elif before < 0 < delta or delta < 0 < before:
                    try:
                        root = _bounded_linear_area(prev-before/slope)
                        add_zero(root,root,True,True)
                        if zero is None:
                            zero = root
                    except ValueError:
                        zero_arithmetic_hold = True
        delta = _bounded_linear_area(delta+jump)
        if band[0] <= h:
            out.append((delta,h,"EXACT"))
            if delta == 0:
                add_zero(h,h,True,True)
                if zero is None:
                    zero = h
        slope = _bounded_linear_area(slope+ds)
        prev = h
    lower = min(out,key=lambda p:(p[0],p[2]!="EXACT",p[1]))
    upper = min(out,key=lambda p:(-p[0],p[2]!="EXACT",p[1]))
    bounds = [{"dwell_delta_s":str(x),"threshold_a":str(h),"side":side}
              for x,h,side in (lower,upper)]
    status = ("ATTAINABLE" if zero is not None else
              "UNASSESSED_EXACT_ARITHMETIC_LIMIT" if zero_arithmetic_hold else
              "UNATTAINABLE")
    pieces = None if zero_arithmetic_hold else [
        {"lower_a":str(lo), "upper_a":str(hi), "lower_included":left, "upper_included":right}
        for lo,hi,left,right in support]
    return bounds, {"status":status, "threshold_a":str(zero) if zero is not None else None,
                    "threshold_support":pieces}


def _strict_threshold_episodes(rows, threshold):
    # A linear segment has no interior extremum. A component starts at
    # the span's left boundary or whenever the next vertex enters >.
    episodes, prior_above = 0, False
    for _, _, current, *_ in rows:
        above = current > threshold
        episodes += above and not prior_above
        prior_above = above
    return episodes


def _strict_threshold_envelope(rows, threshold):
    first = last = None
    count = len(rows)
    for i, row in enumerate(rows):
        if row[2] > threshold:
            first = i if first is None else first
            last = i
    if first is None:
        return None

    def crossing(a, b):
        return _bounded_linear_area(a[0] + (b[0] - a[0]) *
                                    (threshold - a[2]) / (b[2] - a[2]))

    lower = rows[0][0] if first == 0 else crossing(rows[first-1], rows[first])
    upper = rows[-1][0] if last == count-1 else crossing(rows[last], rows[last+1])
    return lower, upper, first == 0, last == count-1


def _threshold_envelope_json(bounds, supported):
    if not supported:
        return None
    if bounds is None:
        return {"status": "EMPTY_STRICT_SUPERLEVEL_SET"}
    a, b, left, right = bounds
    return {"status": "NONEMPTY_STRICT_SUPERLEVEL_SET", "infimum_s": str(a),
            "supremum_s": str(b), "infimum_included": left, "supremum_included": right}


def _threshold_envelope_shift(thin, full):
    if thin is None or full is None:
        return None
    return {name: str(_bounded_linear_area(t - f))
            for name, t, f in zip(("infimum", "supremum"), thin[:2], full[:2], strict=True)}


def _time_charge(rows):
    parts = (Fraction(0), Fraction(0))
    for left, right in zip(rows, rows[1:]):
        parts = _add_polarities(parts, _piecewise_polarity_chord(left, right, axis=0))
    return (*parts, _bounded_linear_area(parts[0] - parts[1]))


def _time_charge_prefix(rows):
    prefix = [(Fraction(0), Fraction(0))]
    for left, right in zip(rows, rows[1:]):
        prefix.append(_add_polarities(prefix[-1], _piecewise_polarity_chord(left, right, axis=0)))
    return prefix


def _local_time_charge_distortion(rows, indices, prefix):
    total = largest = Fraction(0)
    witness = None
    for i, j in zip(indices, indices[1:]):
        thinned = _piecewise_polarity_chord(rows[i], rows[j], axis=0)
        reference = _add_polarities(prefix[j], (-x for x in prefix[i]))
        error = _bounded_linear_area(sum(abs(_bounded_linear_area(a - b))
                                         for a, b in zip(thinned, reference)))
        total = _bounded_linear_area(total + error)
        if error > largest:
            largest = error
            witness = {"chord_ordinals": [i + 1, j + 1],
                       "retained_polarity_charge_C": _polarity_strings(thinned),
                       "recorded_polarity_charge_C": _polarity_strings(reference)}
    return total, largest, witness


def _charge_strings(values):
    return (dict(zip(("positive", "negative", "net"), map(str, values)))
            if values is not None else None)


def _linear_absolute_prefix(rows):
    prefix = [Fraction(0)]
    polarities = (Fraction(0), Fraction(0))
    for left, right in zip(rows, rows[1:]):
        parts = _piecewise_polarity_chord(left, right)
        polarities = _add_polarities(polarities, parts)
        prefix.append(_bounded_linear_area(prefix[-1] + sum(parts)))
    return prefix, polarities


def _linear_absolute_phase(rows, indices, prefix):
    area = total_error = max_error = Fraction(0)
    polarities = (Fraction(0), Fraction(0))
    worst = None
    for i, j in zip(indices, indices[1:]):
        parts = _piecewise_polarity_chord(rows[i], rows[j])
        polarities = _add_polarities(polarities, parts)
        chord = sum(parts)
        area = _bounded_linear_area(area + chord)
        reference = _bounded_linear_area(prefix[j] - prefix[i])
        error = _bounded_linear_area(abs(chord - reference))
        total_error = _bounded_linear_area(total_error + error)
        if worst is None or error > max_error:
            max_error = error
            worst = dict(chord_ordinals=[i+1,j+1], thinned_area_A_V=str(chord),
                         recorded_area_A_V=str(reference))
    return area, total_error, max_error, worst, polarities


def path_stats(rows):
    terms = [_trapezoid(left, right) for left, right in zip(rows, rows[1:])]
    return sum(terms, Fraction(0)), max(abs(row[2]) for row in rows), sum(map(abs, terms), Fraction(0))


def limits(values):
    return {"min": str(min(values)), "max": str(max(values))}


def _largest_chord(rows, indices, coordinate):
    """Return the exact maximum span and earliest original-record witness."""
    value, left, right = max(
        ((abs(rows[j][coordinate] - rows[i][coordinate]), i, j)
         for i, j in zip(indices, indices[1:])),
        key=lambda chord: chord[0],
    )
    return value, [left + 1, right + 1]


def _positive_cap(value, name):
    if value is None:
        return None
    if type(value) is str and DECIMAL.fullmatch(value):
        cap = Fraction(value)
        if cap > 0:
            return cap
    raise ValueError(f"expected a positive exact decimal {name} cap")


def _turn_runs(rows):
    """Yield inclusive index spans of constant-voltage interior turning runs."""
    start = 0
    for stop in range(1, len(rows)):
        if rows[stop][1] == rows[start][1]:
            continue
        if start and ((rows[start - 1][1] < rows[start][1] > rows[stop][1])
                      or (rows[start - 1][1] > rows[start][1] < rows[stop][1])):
            yield start, stop - 1
        start = stop


def _hold_edges(rows):
    """Yield the distinct edges of maximal flat runs of two or more records."""
    start = 0
    for stop in range(1, len(rows) + 1):
        if stop < len(rows) and rows[stop][1] == rows[start][1]:
            continue
        if stop - start >= 2:
            yield start
            yield stop - 1
        start = stop


def _current_crossing_edges(rows):
    """Yield witness records for opposite-sign consecutive nonzero samples."""
    prior = None
    for i, (_, _, current) in enumerate(rows):
        if not current:
            continue
        if prior is not None and (rows[prior][2] < 0) != (current < 0):
            yield prior
            yield i
            if prior + 1 < i:
                yield prior + 1
                yield i - 1
        prior = i


def _omitted_residual(rows, indices, coordinate):
    largest = Fraction(0)
    witness = bracket = None
    for start, stop in zip(indices, indices[1:]):
        if stop == start + 1:
            continue
        t0, t1 = rows[start][0], rows[stop][0]
        v0, v1 = rows[start][coordinate], rows[stop][coordinate]
        slope = (v1 - v0) / (t1 - t0)
        for index in range(start + 1, stop):
            time, value = rows[index][0], rows[index][coordinate]
            error = abs(value - (v0 + slope * (time - t0)))
            if error > largest:
                largest, witness = error, index + 1
                bracket = [start + 1, stop + 1]
    return largest, witness, bracket


def audit(raw, factors, *, max_observed_gap_s=None, require_recorded_voltage_turns=False,
          report_local_area_distortion=False, report_local_area_variation=False,
          required_path_record_ordinals=None, require_recorded_voltage_turn_edges=False,
          require_recorded_voltage_hold_edges=False, require_recorded_current_crossing_edges=False,
          max_observed_voltage_step_v=None, report_omitted_current_residual=False,
          max_omitted_current_residual_a=None, max_omitted_voltage_residual_v=None,
          report_piecewise_linear_absolute_area=False, report_time_charge=False,
          report_local_time_charge_distortion=False, current_dwell_threshold_a=None,
          current_dwell_window_elapsed_s=None, current_dwell_threshold_band_a=None):
    """Replay exact decimal arithmetic; byte pin checks are enforced by the CLI."""
    rows = parse_trace(raw)
    if (type(factors) is not list or not 1 <= len(factors) <= MAX_FACTORS
        or any(type(k) is not int or not 2 <= k <= min(MAX_FACTOR, len(rows) - 2) for k in factors)
        or len(set(factors)) != len(factors)):
        raise ValueError("declare distinct bounded factors with at least one interior record per phase")
    end = len(rows) - 1
    cap = _positive_cap(max_observed_gap_s, "observed-gap")
    voltage_cap = _positive_cap(max_observed_voltage_step_v, "observed-voltage-step")
    residual_cap = _positive_cap(max_omitted_current_residual_a, "omitted-current-residual")
    voltage_residual_cap = _positive_cap(max_omitted_voltage_residual_v, "omitted-voltage-residual")
    show_residual = report_omitted_current_residual or residual_cap is not None
    if type(require_recorded_voltage_turns) is not bool:
        raise ValueError("expected boolean recorded-voltage-turn policy")
    if type(require_recorded_voltage_turn_edges) is not bool:
        raise ValueError("expected boolean recorded-voltage-turn-edge policy")
    if type(require_recorded_voltage_hold_edges) is not bool:
        raise ValueError("expected boolean recorded-voltage-hold-edge policy")
    if type(require_recorded_current_crossing_edges) is not bool:
        raise ValueError("expected boolean recorded-current-crossing-edge policy")
    if type(report_local_area_distortion) is not bool:
        raise ValueError("expected boolean local-area-distortion policy")
    if type(report_local_area_variation) is not bool:
        raise ValueError("expected boolean local-area-variation policy")
    if type(report_omitted_current_residual) is not bool:
        raise ValueError("expected boolean omitted-current-residual policy")
    if type(report_piecewise_linear_absolute_area) is not bool:
        raise ValueError("expected boolean piecewise-linear-absolute-area policy")
    if type(report_time_charge) is not bool:
        raise ValueError("expected boolean time-charge policy")
    if type(report_local_time_charge_distortion) is not bool:
        raise ValueError("expected boolean local-time-charge-distortion policy")
    if current_dwell_threshold_a is not None and (
            type(current_dwell_threshold_a) is not str
            or not DECIMAL.fullmatch(current_dwell_threshold_a)):
        raise ValueError("expected a signed exact decimal current dwell threshold")
    threshold = (Fraction(current_dwell_threshold_a)
                 if current_dwell_threshold_a is not None else None)
    band = None
    if current_dwell_threshold_band_a is not None:
        spec = current_dwell_threshold_band_a
        if (type(spec) is not list or len(spec) != 2
                or any(type(x) is not str or not DECIMAL.fullmatch(x) for x in spec)):
            raise ValueError("expected two exact decimal current threshold band endpoints")
        band = tuple(map(Fraction,spec))
        if band[1] < band[0]:
            raise ValueError("expected an ordered closed current threshold band")
    band_within_budget = len(rows)*sum(factors) <= MAX_THRESHOLD_BAND_WORK
    window = None
    if current_dwell_window_elapsed_s is not None:
        spec = current_dwell_window_elapsed_s
        if ((threshold is None and band is None) or type(spec) is not list or len(spec) != 2
                or any(type(x) is not str or not DECIMAL.fullmatch(x) for x in spec)):
            raise ValueError("expected two exact decimal elapsed window endpoints and a threshold")
        window = tuple(map(Fraction, spec))
        if not 0 <= window[0] < window[1]:
            raise ValueError("expected a positive-length nonnegative elapsed window")
    anchors = required_path_record_ordinals
    if anchors is not None:
        if (type(anchors) is not list or not 1 <= len(anchors) <= len(rows) - 2
                or any(type(x) is not int or not 2 <= x < len(rows) for x in anchors)
                or len(set(anchors)) != len(anchors)):
            raise ValueError("expected distinct one-based interior data-record ordinals")
        anchors = sorted(anchors)
    turns = (list(_turn_runs(rows)) if require_recorded_voltage_turns
             or require_recorded_voltage_turn_edges else [])
    turn_edges = ([i for start, stop in turns for i in
                   ((start,) if start == stop else (start, stop))]
                  if require_recorded_voltage_turn_edges else [])
    hold_edges = set(_hold_edges(rows)) if require_recorded_voltage_hold_edges else set()
    endpoint_hold_edges = hold_edges & {0, end}
    interior_hold_edges = hold_edges - endpoint_hold_edges
    crossing_edges = (set(_current_crossing_edges(rows))
                      if require_recorded_current_crossing_edges else set())
    crossing_endpoints = crossing_edges & {0, end}
    interior_crossings = crossing_edges - crossing_endpoints
    qualify = (cap is not None or voltage_cap is not None or residual_cap is not None
               or voltage_residual_cap is not None or require_recorded_voltage_turns
               or require_recorded_voltage_turn_edges or require_recorded_voltage_hold_edges
               or require_recorded_current_crossing_edges or anchors is not None)
    source_indices = range(len(rows))
    full_gap, full_gap_chord = (_largest_chord(rows, source_indices, 0)
                                if cap is not None else (None, None))
    full_voltage_step, full_voltage_chord = (_largest_chord(rows, source_indices, 1)
                                             if voltage_cap is not None else (None, None))
    full_support = ("HELD_SOURCE_GAP" if cap is not None and full_gap > cap else
                    "HELD_SOURCE_VOLTAGE_STEP" if voltage_cap is not None
                    and full_voltage_step > voltage_cap else "QUALIFIED")
    full_supported = full_support == "QUALIFIED"
    if full_supported:
        area, peak, abs_terms = path_stats(rows)
    else:
        area = abs_terms = None
        peak = max(abs(row[2]) for row in rows)
    linear_prefix, full_polarities = (
        _linear_absolute_prefix(rows) if report_piecewise_linear_absolute_area
        and full_supported else (None, None))
    full_linear_abs = linear_prefix[-1] if linear_prefix is not None else None
    charge = _time_charge(rows) if report_time_charge and full_supported else None
    time_charge_prefix = (_time_charge_prefix(rows)
                          if report_local_time_charge_distortion and full_supported else None)
    full_dwell, full_centroid = (_threshold_dwell_centroid(rows, threshold)
                  if threshold is not None and full_supported else (None, None))
    full_episodes = (_strict_threshold_episodes(rows, threshold)
                     if threshold is not None and full_supported else None)
    full_envelope = (_strict_threshold_envelope(rows, threshold)
                     if threshold is not None and full_supported else None)
    full_window = (_window_threshold_dwell(rows, threshold, window, full_supported)
                   if window is not None and threshold is not None else None)
    prefix = [Fraction(0)]
    variation_prefix = [Fraction(0)]
    if (report_local_area_distortion or report_local_area_variation) and full_supported:
        for left, right in zip(rows, rows[1:]):
            term = _trapezoid(left, right)
            if report_local_area_distortion:
                prefix.append(prefix[-1] + term)
            if report_local_area_variation:
                variation_prefix.append(variation_prefix[-1] + abs(term))
    reports = []
    for k in sorted(factors):
        phases, signed_delta, area_scaled, peak_fraction = [], [], [], []
        local_sums, local_maxima = [], []
        variation_sums, variation_maxima = [], []
        linear_abs_deltas, linear_local_sums, linear_local_maxima = [], [], []
        current_residuals, voltage_residuals = [], []
        charge_error_sums, charge_error_maxima = [], []
        dwell_deltas, episode_deltas, centroid_deltas = [], [], []
        anchors_retained = [0] * k
        if anchors is not None:
            for ordinal in anchors:
                anchors_retained[(ordinal - 1) % k] += 1
        edges_retained = [0] * k
        for edge in turn_edges:
            edges_retained[edge % k] += 1
        # Original global endpoints are retained in every phase.
        holds_retained = [len(endpoint_hold_edges)] * k
        for edge in interior_hold_edges:
            holds_retained[edge % k] += 1
        crossings_retained = [len(crossing_endpoints)] * k
        for edge in interior_crossings:
            crossings_retained[edge % k] += 1
        for phase in range(k):
            # Include only interior positions here, preserving both original endpoints once.
            first = phase if phase else k
            indices = [0, *range(first, end, k), end]
            retained = [rows[j] for j in indices]
            retained_gap, retained_gap_chord = (_largest_chord(rows, indices, 0)
                                                if cap is not None else (None, None))
            retained_voltage_step, retained_voltage_chord = (
                _largest_chord(rows, indices, 1) if voltage_cap is not None else (None, None))
            # The first index congruent to phase on each inclusive run suffices.
            missed = (sum(start + (phase - start) % k > stop for start, stop in turns)
                      if require_recorded_voltage_turns else 0)
            missed_edges = len(turn_edges) - edges_retained[phase]
            missed_hold_edges = len(hold_edges) - holds_retained[phase]
            missed_crossing_edges = len(crossing_edges) - crossings_retained[phase]
            missed_anchors = len(anchors) - anchors_retained[phase] if anchors is not None else 0
            support = (full_support if not full_supported else
                       "HELD_THINNED_GAP" if cap is not None and retained_gap > cap else
                       "HELD_THINNED_VOLTAGE_STEP"
                       if voltage_cap is not None and retained_voltage_step > voltage_cap else
                       "HELD_MISSING_RECORDED_VOLTAGE_TURN" if missed else
                       "HELD_MISSING_RECORDED_VOLTAGE_TURN_EDGE" if missed_edges else
                       "HELD_MISSING_RECORDED_VOLTAGE_HOLD_EDGE" if missed_hold_edges else
                       "HELD_MISSING_REQUIRED_PATH_RECORD" if missed_anchors else
                       "HELD_MISSING_RECORDED_CURRENT_CROSSING_EDGE"
                       if missed_crossing_edges else "QUALIFIED")
            current_residual = current_witness = None
            voltage_residual = voltage_witness = voltage_bracket = None
            if support == "QUALIFIED":
                if show_residual:
                    current_residual, current_witness, _ = _omitted_residual(rows, indices, 2)
                    current_residuals.append(current_residual)
                if voltage_residual_cap is not None:
                    voltage_residual, voltage_witness, voltage_bracket = _omitted_residual(
                        rows, indices, 1)
                    voltage_residuals.append(voltage_residual)
                if residual_cap is not None and current_residual > residual_cap:
                    support = "HELD_THINNED_CURRENT_RESIDUAL"
                elif voltage_residual_cap is not None and voltage_residual > voltage_residual_cap:
                    support = "HELD_THINNED_VOLTAGE_RESIDUAL"
            supported = support == "QUALIFIED"
            norm = delta = thin_area = local_sum = local_max = variation_sum = variation_max = None
            thin_linear_abs = linear_abs_delta = linear_local_sum = linear_local_max = linear_worst = None
            thin_polarities = polarity_delta = None
            thin_charge = charge_delta = None
            charge_error_sum = charge_error_max = charge_error_worst = None
            thin_dwell = dwell_delta = thin_episodes = episode_delta = thin_envelope = None
            thin_centroid = centroid_delta = None
            if band is not None:
                band_result = {"status":"QUALIFIED","bounds_s":None,"zero_attainability":None}
                if not supported:
                    band_result["status"] = "HOLD_UNQUALIFIED_RECONSTRUCTION"
                elif window is not None and window[1] > rows[-1][0]-rows[0][0]:
                    band_result["status"] = "HOLD_WINDOW_OUTSIDE_RECORDED_SPAN"
                elif not band_within_budget:
                    band_result["status"] = "HOLD_WORK_LIMIT"
                else:
                    try:
                        bounds, zero = _dwell_band_delta(rows,retained,band,window)
                        band_result.update(bounds_s=bounds,zero_attainability=zero)
                    except ValueError:
                        band_result["status"] = "HOLD_EXACT_ARITHMETIC_LIMIT"
            if full_window is not None:
                thin_window = _window_threshold_dwell(retained, threshold, window, supported)
                a, b = thin_window["dwell_s"], full_window["dwell_s"]
                thin_window["minus_full_s"] = (
                    str(_bounded_linear_area(Fraction(a) - Fraction(b)))
                    if a is not None and b is not None else None)
            if supported:
                if threshold is not None:
                    thin_dwell, thin_centroid = _threshold_dwell_centroid(retained, threshold)
                    if thin_centroid is not None and full_centroid is not None:
                        centroid_delta = _bounded_linear_area(thin_centroid - full_centroid)
                        centroid_deltas.append(centroid_delta)
                    dwell_delta = _bounded_linear_area(thin_dwell - full_dwell)
                    dwell_deltas.append(dwell_delta)
                    thin_episodes = _strict_threshold_episodes(retained, threshold)
                    episode_delta = thin_episodes - full_episodes
                    episode_deltas.append(episode_delta)
                    thin_envelope = _strict_threshold_envelope(retained, threshold)
                if report_time_charge:
                    thin_charge = _time_charge(retained)
                    charge_delta = tuple(_bounded_linear_area(x - y)
                                         for x, y in zip(thin_charge, charge))
                if report_local_time_charge_distortion:
                    charge_error_sum, charge_error_max, charge_error_worst = (
                        _local_time_charge_distortion(rows, indices, time_charge_prefix))
                    charge_error_sums.append(charge_error_sum)
                    charge_error_maxima.append(charge_error_max)
                if report_piecewise_linear_absolute_area:
                    (thin_linear_abs, linear_local_sum, linear_local_max,
                     linear_worst, thin_polarities) = _linear_absolute_phase(rows, indices, linear_prefix)
                    polarity_delta = _add_polarities(thin_polarities, (-x for x in full_polarities))
                    linear_abs_delta = _bounded_linear_area(thin_linear_abs - full_linear_abs)
                    linear_abs_deltas.append(linear_abs_delta)
                    linear_local_sums.append(linear_local_sum)
                    linear_local_maxima.append(linear_local_max)
                thin_area, thin_peak, _ = path_stats(retained)
                delta = thin_area - area
                signed_delta.append(delta)
                if report_local_area_distortion:
                    errors = [abs(_trapezoid(rows[i], rows[j]) - (prefix[j] - prefix[i]))
                              for i, j in zip(indices, indices[1:])]
                    local_sum, local_max = sum(errors, Fraction(0)), max(errors)
                    local_sums.append(local_sum)
                    local_maxima.append(local_max)
                if report_local_area_variation:
                    errors = [
                        abs(abs(_trapezoid(rows[i], rows[j])) -
                            (variation_prefix[j] - variation_prefix[i]))
                        for i, j in zip(indices, indices[1:])
                    ]
                    variation_sum, variation_max = sum(errors, Fraction(0)), max(errors)
                    variation_sums.append(variation_sum)
                    variation_maxima.append(variation_max)
                if abs_terms:
                    norm = abs(delta) / abs_terms
                    area_scaled.append(norm)
            else:
                thin_peak = max(abs(row[2]) for row in retained)
            if peak:
                peak_fraction.append(thin_peak / peak)
            phases.append({"phase": phase, "retained": len(retained),
                           "area_A_V": str(thin_area) if supported else None,
                           "peak_A": str(thin_peak),
                           "area_minus_full_A_V": str(delta) if supported else None,
                           "normalized_absolute_area_error": str(norm) if norm is not None else None,
                           "peak_fraction": str(peak_fraction[-1]) if peak else None,
                           **({"largest_retained_gap_s": str(retained_gap),
                               "largest_retained_gap_chord_ordinals": retained_gap_chord}
                              if cap is not None else {}),
                           **({"largest_retained_voltage_step_v": str(retained_voltage_step),
                               "largest_retained_voltage_step_chord_ordinals":
                                   retained_voltage_chord} if voltage_cap is not None else {}),
                           **({"missed_recorded_voltage_turns": missed}
                              if require_recorded_voltage_turns else {}),
                           **({"missed_recorded_voltage_turn_edges": missed_edges}
                              if require_recorded_voltage_turn_edges else {}),
                           **({"missed_recorded_voltage_hold_edges": missed_hold_edges}
                              if require_recorded_voltage_hold_edges else {}),
                           **({"missed_recorded_current_crossing_edges": missed_crossing_edges}
                              if require_recorded_current_crossing_edges else {}),
                           **({"missed_required_path_records": missed_anchors}
                              if anchors is not None else {}),
                           **({"absolute_chord_area_error_sum_A_V": str(local_sum) if supported else None,
                               "absolute_chord_area_error_max_A_V": str(local_max) if supported else None}
                              if report_local_area_distortion else {}),
                           **({"absolute_chord_term_sum_error_sum_A_V":
                                   str(variation_sum) if supported else None,
                               "absolute_chord_term_sum_error_max_A_V":
                                   str(variation_max) if supported else None}
                              if report_local_area_variation else {}),
                           **({"max_omitted_current_residual_A":
                                   str(current_residual) if current_residual is not None else None,
                               "max_omitted_current_residual_record_ordinal": current_witness}
                              if show_residual else {}),
                           **({"max_omitted_voltage_residual_V":
                                   str(voltage_residual) if voltage_residual is not None else None,
                               "max_omitted_voltage_residual_record_ordinal": voltage_witness,
                               "max_omitted_voltage_residual_chord_ordinals": voltage_bracket}
                              if voltage_residual_cap is not None else {}),
                           **({"piecewise_linear_absolute_area_A_V":
                                   str(thin_linear_abs) if supported else None,
                               "piecewise_linear_absolute_area_minus_full_A_V":
                                   str(linear_abs_delta) if supported else None,
                               "piecewise_linear_absolute_chord_error_sum_A_V":
                                   str(linear_local_sum) if supported else None,
                               "piecewise_linear_absolute_chord_error_max_A_V":
                                   str(linear_local_max) if supported else None,
                               "piecewise_linear_absolute_worst_chord": linear_worst,
                               "piecewise_linear_area_by_current_polarity_A_V":
                                   _polarity_strings(thin_polarities),
                               "piecewise_linear_area_by_current_polarity_minus_full_A_V":
                                   _polarity_strings(polarity_delta)}
                              if report_piecewise_linear_absolute_area else {}),
                           **({"piecewise_linear_time_charge_C": _charge_strings(thin_charge),
                               "piecewise_linear_time_charge_minus_full_C": _charge_strings(charge_delta)}
                              if report_time_charge else {}),
                           **({"absolute_chord_polarity_charge_error_sum_C":
                                   str(charge_error_sum) if supported else None,
                               "absolute_chord_polarity_charge_error_max_C":
                                   str(charge_error_max) if supported else None,
                               "absolute_chord_polarity_charge_worst_chord": charge_error_worst}
                              if report_local_time_charge_distortion else {}),
                           **({"piecewise_linear_time_above_current_s":
                                   str(thin_dwell) if supported else None,
                               "piecewise_linear_time_above_current_minus_full_s":
                                   str(dwell_delta) if supported else None,
                               "piecewise_linear_above_current_centroid_elapsed_s":
                                   str(thin_centroid) if thin_centroid is not None else None,
                               "piecewise_linear_above_current_centroid_minus_full_s":
                                   str(centroid_delta) if centroid_delta is not None else None,
                               "piecewise_linear_above_current_episodes": thin_episodes,
                               "piecewise_linear_above_current_episodes_minus_full": episode_delta,
                               "piecewise_linear_above_current_envelope":
                                   _threshold_envelope_json(thin_envelope, supported),
                               "piecewise_linear_above_current_envelope_minus_full_s":
                                   _threshold_envelope_shift(thin_envelope, full_envelope)}
                              if threshold is not None else {}),
                           **({"piecewise_linear_above_current_window": thin_window}
                              if full_window is not None else {}),
                           **({"piecewise_linear_dwell_delta_threshold_band": band_result}
                              if band is not None else {}),
                           **({"integral_support": support} if qualify else {})})
        reports.append({"factor": k, "phases": phases,
                        "area_minus_full_A_V_range": limits(signed_delta) if signed_delta else None,
                        "normalized_absolute_area_error_range": limits(area_scaled) if area_scaled else None,
                        "peak_fraction_range": limits(peak_fraction) if peak else None,
                        **({"absolute_chord_area_error_sum_A_V_range": limits(local_sums) if local_sums else None,
                            "absolute_chord_area_error_max_A_V_range": limits(local_maxima) if local_maxima else None}
                           if report_local_area_distortion else {}),
                        **({"absolute_chord_term_sum_error_sum_A_V_range":
                                limits(variation_sums) if variation_sums else None,
                            "absolute_chord_term_sum_error_max_A_V_range":
                                limits(variation_maxima) if variation_maxima else None}
                           if report_local_area_variation else {}),
                        **({"max_omitted_current_residual_A_range":
                                limits(current_residuals) if current_residuals else None}
                           if show_residual else {}),
                        **({"max_omitted_voltage_residual_V_range":
                                limits(voltage_residuals) if voltage_residuals else None}
                           if voltage_residual_cap is not None else {}),
                        **({"piecewise_linear_absolute_area_minus_full_A_V_range":
                                limits(linear_abs_deltas) if linear_abs_deltas else None,
                            "piecewise_linear_absolute_chord_error_sum_A_V_range":
                                limits(linear_local_sums) if linear_local_sums else None,
                            "piecewise_linear_absolute_chord_error_max_A_V_range":
                                limits(linear_local_maxima) if linear_local_maxima else None}
                           if report_piecewise_linear_absolute_area else {}),
                        **({"absolute_chord_polarity_charge_error_sum_C_range":
                                limits(charge_error_sums) if charge_error_sums else None,
                            "absolute_chord_polarity_charge_error_max_C_range":
                                limits(charge_error_maxima) if charge_error_maxima else None}
                           if report_local_time_charge_distortion else {}),
                        **({"piecewise_linear_time_above_current_minus_full_s_range":
                                limits(dwell_deltas) if dwell_deltas else None,
                            "piecewise_linear_above_current_centroid_minus_full_s_range":
                                limits(centroid_deltas) if centroid_deltas else None,
                            "piecewise_linear_above_current_episodes_minus_full_range":
                                {"min": min(episode_deltas), "max": max(episode_deltas)}
                                if episode_deltas else None}
                           if threshold is not None else {}),
                        **({"integral_qualified_phases": len(signed_delta),
                            "total_phases": k} if qualify else {})})
    return {"scope": "ONE_RECORDED_TRACE_PHASE_SENSITIVITY_NOT_ENERGY_OR_KINETICS",
            "full": {"recorded_rows": len(rows), "area_A_V": str(area) if full_supported else None,
                     "peak_A": str(peak),
                     "absolute_trapezoid_terms_A_V": str(abs_terms) if full_supported else None,
                     **({"largest_observed_gap_s": str(full_gap), "gap_cap_s": str(cap),
                         "largest_observed_gap_chord_ordinals": full_gap_chord}
                        if cap is not None else {}),
                     **({"largest_observed_voltage_step_v": str(full_voltage_step),
                         "largest_observed_voltage_step_chord_ordinals": full_voltage_chord,
                         "voltage_step_cap_v": str(voltage_cap)} if voltage_cap is not None else {}),
                     **({"recorded_voltage_turn_runs": len(turns)}
                        if require_recorded_voltage_turns else {}),
                     **({"recorded_voltage_turn_edges": len(turn_edges)}
                        if require_recorded_voltage_turn_edges else {}),
                     **({"recorded_voltage_hold_edges": len(hold_edges)}
                        if require_recorded_voltage_hold_edges else {}),
                     **({"recorded_current_crossing_edges": len(crossing_edges)}
                        if require_recorded_current_crossing_edges else {}),
                     **({"required_path_record_ordinals": anchors} if anchors is not None else {}),
                     **({"omitted_current_residual_cap_A": str(residual_cap)}
                        if residual_cap is not None else {}),
                     **({"omitted_voltage_residual_cap_V": str(voltage_residual_cap)}
                        if voltage_residual_cap is not None else {}),
                     **({"piecewise_linear_absolute_area_A_V":
                             str(full_linear_abs) if full_supported else None,
                         "piecewise_linear_area_by_current_polarity_A_V":
                             _polarity_strings(full_polarities)}
                        if report_piecewise_linear_absolute_area else {}),
                     **({"piecewise_linear_time_charge_C": _charge_strings(charge)}
                        if report_time_charge else {}),
                     **({"current_dwell_threshold_a": str(threshold),
                         "piecewise_linear_time_above_current_s":
                             str(full_dwell) if full_supported else None,
                         "piecewise_linear_above_current_centroid_elapsed_s":
                             str(full_centroid) if full_centroid is not None else None,
                         "piecewise_linear_above_current_episodes": full_episodes,
                         "piecewise_linear_above_current_envelope":
                             _threshold_envelope_json(full_envelope, full_supported)}
                        if threshold is not None else {}),
                     **({"current_dwell_window_elapsed_s": list(map(str, window))}
                        if window is not None else {}),
                     **({"piecewise_linear_above_current_window": full_window}
                        if full_window is not None else {}),
                     **({"current_dwell_threshold_band_a": list(map(str,band))}
                        if band is not None else {}),
                     **({"integral_support": full_support}
                        if qualify else {})},
            "factors": reports}


def pinned(path, expected):
    data = read_bounded(path)
    if not SHA.fullmatch(expected) or sha256(data).hexdigest() != expected:
        raise ValueError("external SHA-256 mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("trace", "plan"):
        parser.add_argument(kind, type=Path)
        parser.add_argument(f"--expected-{kind}-sha256", required=True)
    args = parser.parse_args()
    try:
        data = pinned(args.trace, args.expected_trace_sha256)
        plan = json.loads(pinned(args.plan, args.expected_plan_sha256), object_pairs_hook=unique_pairs)
        required = {"factors", "trace_sha256"}
        gap_key = "max_observed_gap_s"
        voltage_step_key = "max_observed_voltage_step_v"
        turns_key = "require_recorded_voltage_turns"
        edges_key = "require_recorded_voltage_turn_edges"
        hold_edges_key = "require_recorded_voltage_hold_edges"
        crossing_key = "require_recorded_current_crossing_edges"
        local_key = "report_local_area_distortion"
        variation_key = "report_local_area_variation"
        anchors_key = "required_path_record_ordinals"
        current_residual_key = "report_omitted_current_residual"
        current_residual_cap_key = "max_omitted_current_residual_a"
        voltage_residual_cap_key = "max_omitted_voltage_residual_v"
        linear_abs_key = "report_piecewise_linear_absolute_area"
        charge_key = "report_time_charge"
        local_charge_key = "report_local_time_charge_distortion"
        threshold_key = "current_dwell_threshold_a"
        window_key = "current_dwell_window_elapsed_s"
        band_key = "current_dwell_threshold_band_a"
        optional = {gap_key, voltage_step_key, turns_key, edges_key, hold_edges_key, local_key,
                    variation_key, anchors_key, crossing_key, current_residual_key,
                    current_residual_cap_key, voltage_residual_cap_key, linear_abs_key, charge_key,
                    local_charge_key, threshold_key, window_key, band_key}
        if (type(plan) is not dict
                or not required <= plan.keys() <= required | optional
                or any(key in plan and plan[key] is None
                       for key in (gap_key, voltage_step_key, anchors_key, current_residual_cap_key,
                                   voltage_residual_cap_key, threshold_key, window_key, band_key))):
            raise ValueError("expected frozen factors, trace_sha256 and optional path policies")
        if plan["trace_sha256"] != args.expected_trace_sha256:
            raise ValueError("frozen plan references different trace bytes")
        result = audit(data, plan["factors"], max_observed_gap_s=plan.get(gap_key),
                       require_recorded_voltage_turns=plan.get(turns_key, False),
                       report_local_area_distortion=plan.get(local_key, False),
                       report_local_area_variation=plan.get(variation_key, False),
                       required_path_record_ordinals=plan.get(anchors_key),
                       require_recorded_voltage_turn_edges=plan.get(edges_key, False),
                       require_recorded_voltage_hold_edges=plan.get(hold_edges_key, False),
                       require_recorded_current_crossing_edges=plan.get(crossing_key, False),
                       max_observed_voltage_step_v=plan.get(voltage_step_key),
                       report_omitted_current_residual=plan.get(current_residual_key, False),
                       max_omitted_current_residual_a=plan.get(current_residual_cap_key),
                       max_omitted_voltage_residual_v=plan.get(voltage_residual_cap_key),
                       report_piecewise_linear_absolute_area=plan.get(linear_abs_key, False),
                       report_time_charge=plan.get(charge_key, False),
                       report_local_time_charge_distortion=plan.get(local_charge_key, False),
                       current_dwell_threshold_a=plan.get(threshold_key),
                       current_dwell_window_elapsed_s=plan.get(window_key),
                       current_dwell_threshold_band_a=plan.get(band_key))
    except (OSError, ValueError, csv.Error, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"trace phase audit unavailable: {exc}\n")
    print(json.dumps({**result, "trace_sha256": args.expected_trace_sha256,
                      "plan_sha256": args.expected_plan_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
