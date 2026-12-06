#!/usr/bin/env python3
"""Qualify an attained two-window voltage pair using prior deskew evidence.

The frozen plan determines landmark roster/support and prior offset, fixed
drive-clock apertures, input/contrast voltage tolerances and the maximum
PWL segment gap. Calibration landmarks and the measured waveform receipt
are independently byte-pinned. Configuration and source IDs are declared
provenance, not a hardware attestation. The observed waveform is one
acquisition; A and B share one offset, not two best-fitting shifts. A plan
can also gate transfer on an externally justified calibration lifetime. This
requires an externally identified common clock epoch and enclosing acquisition
times for both captures in that epoch (not trace-relative sample times).
Age is evaluated conservatively across both complete enclosures; timestamps
and lifetime bounds are declarations, not proof of stability.
A frozen voltage_route optionally binds the calibration and waveform to
one fixture and to ordered, distinct drive and reference path identities.
This checks declared assignments and subtraction orientation, not wiring,
electrical continuity, or the physical location of the reference plane.
A separate frozen calibration_regime optionally binds both captures to a
declared path/load state, acquisition range and stimulus chronology. Equal
route identity, age and generic configuration alone do not establish transfer
across these operating conditions. The digests identify declared descriptors,
not evidence that the physical captures attained those conditions.
A frozen passive_reference can require two distinct passive challenge
observations, one declared for each capture. Each signed current and
voltage enclosure must lie wholly inside the fixed bands; name equality
or merely overlapping bounds is not enough. The receipt verifies declared
observation lineage and enclosure only, not the raw observations, actual
reference plane, impedance, or adequacy of calibration transfer. A plan
may also bound signed trace-minus-calibration change in both quantities.
That gate checks the full Cartesian enclosure; it assumes neither common
error cancellation nor dependence between declared enclosures. An optional
frozen observation roster pins both original-capture and passive-observation
identities by role to detect substituted or swapped passive references even
when both have valid and distinct declarations. It does not attest bytes.
An optional timing gate additionally requires those rostered observations
to be definitely within their role-specific signed capture-minus-observation
windows on the same declared transfer clock. A distant or ambiguously
timed control cannot establish local transfer even if its bands agree. A
separate optional observation-to-observation window checks the relative
timing of the two passive challenges themselves; valid parent capture age
does not establish ordering or separation of the passive observations.
A separate conditioning gate compares frozen per-role setup declarations
for the passive observations themselves. Parent capture route/regime or
matching challenge values cannot stand in for challenge setup evidence.
These are declared descriptors, not attestations of physical setup.

The declared boxcar, piecewise-linear scalar traces, constant translation,
and common constant path-drop are externally justified assumptions. If the
actual instrument uses another averaging kernel, the math is not a
replacement. A path-drop band widens both absolute means, but the *same*
drop cancels for B−A. An alternate explicitly declared model adds a hard
bound on the B-minus-A change in path drop. The A drop and change are a
Cartesian box independent of allowed clock translation; the same A drop
still cancels, but the declared change remains. An optional signed pointwise
voltage envelope for each aperture also checks every time and allowed offset:
mean equality alone can conceal cancelling excursions. In the constant-drop
model an optional separate inter-aperture envelope also gates the entire
gap, which can hide excursions outside both measurement windows. The
two-window differential model does not bound drop in that gap. Optional
fixed-time failure certificates distinguish a violation under every allowed
offset and drop from merely possible violations. Missing support for one
pointwise gate prevents PASS but does not erase an independently certain
failure of a different gate. These are bounds
under the same interpolation and constant drop assumptions, not bounds on
unobserved between-sample transients. No device state is inferred.
"""
import argparse
from collections import deque
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields, budget
    from . import (audit_wgfmu_boxcar_terminal_mean as mean,
                   audit_wgfmu_landmark_offset as deskew,
                   audit_wgfmu_paired_aperture_contrast as contrast)
else:
    from audit_paired_current_dwell import number, unique_fields, budget
    import audit_wgfmu_boxcar_terminal_mean as mean
    import audit_wgfmu_landmark_offset as deskew
    import audit_wgfmu_paired_aperture_contrast as contrast

MAX_BYTES = 1_500_000
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
MODEL = "DECLARED_BOXCAR_PWL_CONSTANT_CLOCK_TRANSLATION_AND_PATH_DROP"
DIFFERENTIAL_MODEL = MODEL + "_WITH_DIFFERENTIAL_PATH_DROP"
EXACT = re.compile(r"-?[0-9]+(?:/[1-9][0-9]*)?\Z")


def _digest(value):
    if type(value) is not str or not DIGEST.fullmatch(value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _open(raw, expected):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected a bounded nonempty receipt")
    if sha256(raw).hexdigest() != _digest(expected):
        raise ValueError("bytes do not match externally pinned receipt")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _schema(row, fields):
    if type(row) is not dict or row.keys() != set(fields.split()):
        raise ValueError("invalid fields in plan or receipt")


def _interval(values, parse=number):
    if type(values) is not list or len(values) != 2:
        raise ValueError("expected closed interval")
    lo, hi = map(parse, values)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def _derived(x):
    if type(x) is not str or len(x) > 3700 or not EXACT.fullmatch(x):
        raise ValueError("nonportable exact derived number")
    out = Fraction(x)
    budget(out)
    return out


def _gate(measured, target):
    if measured[0] >= target[0] and measured[1] <= target[1]:
        return "PASS"
    if measured[1] < target[0] or measured[0] > target[1]:
        return "FAIL"
    return "HOLD"


def _check_transfer(policy, cal, trace):
    _schema(policy, "clock_epoch_sha256 max_calibration_age_s")
    epoch = _digest(policy["clock_epoch_sha256"])
    horizon = number(policy["max_calibration_age_s"])
    if horizon <= 0:
        raise ValueError("calibration lifetime must be positive")
    captures = []
    for record in (cal, trace):
        _schema(record, "clock_epoch_sha256 enclosure_s")
        if _digest(record["clock_epoch_sha256"]) != epoch:
            raise ValueError("capture time does not use the frozen transfer clock epoch")
        captures.append(_interval(record["enclosure_s"]))
    (cal_start,cal_end), (trace_start,trace_end) = captures
    age = trace_start-cal_end, trace_end-cal_start
    budget(*age)
    return {"clock_epoch_sha256":epoch, "age_s":list(map(str,age)),
            "max_calibration_age_s":str(horizon),
            "status":"PASS" if 0 <= age[0] and age[1] <= horizon else "HOLD"}


ROUTE_FIELDS = ("fixture_sha256", "drive_path_sha256", "reference_path_sha256")


def _voltage_route(row):
    _schema(row, " ".join(ROUTE_FIELDS))
    route = {field:_digest(row[field]) for field in ROUTE_FIELDS}
    if route["drive_path_sha256"] == route["reference_path_sha256"]:
        raise ValueError("voltage route requires distinct drive and reference paths")
    return route


def _check_route(expected, cal, trace):
    expected = _voltage_route(expected)
    mismatches = {}
    for label, declaration in (("calibration", cal), ("trace", trace)):
        route = _voltage_route(declaration)
        mismatches[label] = [field for field in ROUTE_FIELDS if route[field] != expected[field]]
    return {"status":"HOLD" if any(mismatches.values()) else "PASS",
            "expected":expected, "mismatched_fields":mismatches}


REGIME_FIELDS = ("load_state_sha256", "range_state_sha256", "stimulus_chronology_sha256")


def _check_regime(expected, cal, trace):
    for row in (expected, cal, trace):
        _schema(row, " ".join(REGIME_FIELDS))
        for value in row.values():
            _digest(value)
    mismatches = {label:[field for field in REGIME_FIELDS if observed[field] != expected[field]]
                  for label, observed in (("calibration", cal), ("trace", trace))}
    return {"status":"HOLD" if any(mismatches.values()) else "PASS",
            "expected":expected, "mismatched_fields":mismatches}


PASSIVE_CONDITION_FIELDS = (
    "measurement_route_sha256", "range_state_sha256", "challenge_sequence_sha256",
)


def _passive_conditioning(raw):
    _schema(raw, " ".join(PASSIVE_CONDITION_FIELDS))
    return {k: _digest(raw[k]) for k in PASSIVE_CONDITION_FIELDS}


def _check_passive_reference(policy, cal, trace, used_sources, parent_captures,
                             transfer, parent_times):
    base_fields = "reference_sha256 target_current_a target_voltage_v"
    delta_fields = {f: f"target_trace_minus_calibration_{f}"
                    for f in ("current_a", "voltage_v")}
    delta_enabled = type(policy) is dict and any(k in policy for k in delta_fields.values())
    roster_enabled = type(policy) is dict and "observation_roster" in policy
    timing_enabled = type(policy) is dict and "observation_timing" in policy
    conditioning_enabled = type(policy) is dict and "observation_conditioning" in policy
    _schema(policy, base_fields + (" " + " ".join(delta_fields.values()) if delta_enabled else "")
            + (" observation_roster" if roster_enabled else "")
            + (" observation_timing" if timing_enabled else "")
            + (" observation_conditioning" if conditioning_enabled else ""))
    roster = {}
    if roster_enabled:
        declared = policy["observation_roster"]
        _schema(declared, "calibration trace")
        for label, entry in declared.items():
            _schema(entry, "capture_sha256 observation_sha256")
            roster[label] = tuple(_digest(entry[k]) for k in ("capture_sha256", "observation_sha256"))
        if len({digest for pair in roster.values() for digest in pair}) != 4:
            raise ValueError("passive observation roster requires four distinct identities")
    conditions = {}
    if conditioning_enabled:
        if not roster_enabled:
            raise ValueError("passive observation conditioning requires a frozen roster")
        declared = policy["observation_conditioning"]
        _schema(declared, "calibration trace")
        conditions = {role: _passive_conditioning(row) for role, row in declared.items()}
    timing_targets = {}
    pair_timing_target = None
    observation_stamps = {}
    if timing_enabled:
        if transfer is None or not roster_enabled:
            raise ValueError("passive observation timing requires a frozen roster and transfer clock")
        timing = policy["observation_timing"]
        pair_key = "trace_minus_calibration_observation_s"
        pair_enabled = type(timing) is dict and pair_key in timing
        _schema(timing, "calibration_capture_minus_observation_s trace_capture_minus_observation_s"
                + (" " + pair_key if pair_enabled else ""))
        if pair_enabled:
            pair_timing_target = _interval(timing[pair_key])
        for label in ("calibration", "trace"):
            timing_targets[label] = _interval(timing[f"{label}_capture_minus_observation_s"])
        _schema(transfer, "clock_epoch_sha256 max_calibration_age_s")
        epoch = _digest(transfer["clock_epoch_sha256"])

        def stamp(record):
            _schema(record, "clock_epoch_sha256 enclosure_s")
            if _digest(record["clock_epoch_sha256"]) != epoch:
                raise ValueError("passive observation or capture uses a different transfer clock epoch")
            return _interval(record["enclosure_s"])

    delta_targets = ({f: _interval(policy[k]) for f, k in delta_fields.items()}
                     if delta_enabled else {})
    reference = _digest(policy["reference_sha256"])
    targets = {f: _interval(policy[f"target_{f}"]) for f in ("current_a", "voltage_v")}
    reports, captures, sources = {}, {}, set(used_sources) | {reference}
    for label, row in (("calibration", cal), ("trace", trace)):
        _schema(row, "reference_sha256 observation_sha256 current_a voltage_v"
                + (" observation_time" if timing_enabled else "")
                + (" conditioning" if conditioning_enabled else ""))
        identity = _digest(row["reference_sha256"])
        source = _digest(row["observation_sha256"])
        distinct = source not in sources
        sources.add(source)
        captured = {f: _interval(row[f]) for f in targets}
        captures[label] = captured
        checks = {f: _gate(captured[f], band) for f, band in targets.items()}
        report = {"reference_matches": identity == reference,
                  "distinct_observation": distinct, "checks": checks}
        if roster_enabled:
            expected_parent, expected_observation = roster[label]
            report["frozen_capture_matches"] = parent_captures[label] == expected_parent
            report["frozen_observation_matches"] = source == expected_observation
        if conditioning_enabled:
            observed_conditions = _passive_conditioning(row["conditioning"])
            report["conditioning_mismatches"] = [
                field for field in PASSIVE_CONDITION_FIELDS
                if conditions[label][field] != observed_conditions[field]
            ]
        if timing_enabled:
            cl, ch = stamp(parent_times[label])
            ol, oh = observation_stamps[label] = stamp(row["observation_time"])
            delta = cl - oh, ch - ol
            budget(*delta)
            target = timing_targets[label]
            report["capture_minus_observation_s"] = {
                "clock_epoch_sha256": epoch, "enclosure": list(map(str, delta)),
                "target": list(map(str, target)), "status": _gate(delta, target)}
        reports[label] = report
    ok = all(x.get("frozen_capture_matches", True) and
             x.get("frozen_observation_matches", True) and x["reference_matches"] and x["distinct_observation"] and
             not x.get("conditioning_mismatches") and
             x.get("capture_minus_observation_s", {"status": "PASS"})["status"] == "PASS" and
             all(v == "PASS" for v in x["checks"].values()) for x in reports.values())
    result = {"reference_sha256": reference, "captures": reports}
    if pair_timing_target is not None:
        cl, ch = observation_stamps["calibration"]
        tl, th = observation_stamps["trace"]
        pair_delta = tl - ch, th - cl
        budget(*pair_delta)
        pair_status = _gate(pair_delta, pair_timing_target)
        ok &= pair_status == "PASS"
        result["trace_minus_calibration_observation_s"] = {
            "clock_epoch_sha256": epoch, "enclosure": list(map(str, pair_delta)),
            "target": list(map(str, pair_timing_target)), "status": pair_status}
    if delta_enabled:
        differences = {}
        for field, band in delta_targets.items():
            cal_lo, cal_hi = captures["calibration"][field]
            trace_lo, trace_hi = captures["trace"][field]
            delta = trace_lo - cal_hi, trace_hi - cal_lo
            budget(*delta)
            status = _gate(delta, band)
            ok &= status == "PASS"
            differences[field] = {"enclosure": list(map(str, delta)),
                                  "target": list(map(str, band)), "status": status}
        result["trace_minus_calibration"] = differences
    return {"status": "PASS" if ok else "HOLD", **result}


def _pointwise_extrema(drive, ref, aperture, offset):
    """Extremize D(x)-R(y) over the strip on the declared PWL grid.

    A cell is affine and every vertex is either on a drive grid line or
    where a reference grid line meets a strip edge. On each drive grid
    line, only the two y endpoints and extremal interior reference knots
    are needed. Each reference knot enters and leaves the monotone
    queues once, avoiding a Cartesian knot traversal.
    """
    a, b = aperture
    lo, hi = offset
    xs = [a, *(x for x in drive.t if a < x < b), b]
    lowq, highq = deque(), deque()
    next_ref = 0
    lower = upper = None

    def consider(x, y):
        nonlocal lower, upper
        error = drive.value(x) - ref.value(y)
        shift = x-y
        budget(error, shift)
        corner = error, x, shift
        if lower is None or corner < lower:
            lower = corner
        if upper is None or corner > upper:
            upper = corner

    for x in xs:
        yl, yh = x-hi, x-lo
        while next_ref < len(ref.t) and ref.t[next_ref] <= yh:
            j = next_ref
            next_ref += 1
            while lowq and ref.v[lowq[-1]] > ref.v[j]:
                lowq.pop()
            while highq and ref.v[highq[-1]] < ref.v[j]:
                highq.pop()
            lowq.append(j)
            highq.append(j)
        for q in (lowq, highq):
            while q and ref.t[q[0]] < yl:
                q.popleft()
            if q:
                consider(x, ref.t[q[0]])
        consider(x, yl)
        consider(x, yh)
    for y in ref.t:
        xl, xh = max(a, y+lo), min(b, y+hi)
        if xl <= xh:
            consider(xl, y)
            consider(xh, y)
    return lower, upper


def _fixed_time_failure(drive, ref, times, offsets, drop, drift, target):
    """Certify failure only when one fixed time misses the band for every
    shift/drop. The candidate roster is sufficient, not exhaustive.
    """
    for time in dict.fromkeys(times):
        left, right = time - offsets[1], time - offsets[0]
        refs = [ref.value(left), ref.value(right),
                *(v for x, v in zip(ref.t, ref.v) if left < x < right)]
        level = drive.value(time)
        enclosure = (level - max(refs) - drop[1] - drift[1],
                     level - min(refs) - drop[0] - drift[0])
        budget(*enclosure)
        if _gate(enclosure, target) == "FAIL":
            return {"drive_time_s": str(time), "enclosure_v": list(map(str, enclosure))}
    return None


def audit(raw_plan, plan_sha, raw_calibration, calibration_sha, raw_trace, trace_sha):
    if len({_digest(plan_sha), _digest(calibration_sha), _digest(trace_sha)}) != 3:
        raise ValueError("plan, calibration and measurement must be independently identified")
    plan = _open(raw_plan, plan_sha)
    cal = _open(raw_calibration, calibration_sha)
    trace = _open(raw_trace, trace_sha)
    plan_fields = ("model configuration_sha256 landmark_plan aperture_a_s aperture_b_s "
                   "max_adjacent_gap_s path_drop_v target_a_v target_b_v max_abs_contrast_v")
    differential = type(plan) is dict and plan.get("model") == DIFFERENTIAL_MODEL
    transfer = type(plan) is dict and "calibration_transfer" in plan
    route_bound = type(plan) is dict and "voltage_route" in plan
    regime_bound = type(plan) is dict and "calibration_regime" in plan
    passive_bound = type(plan) is dict and "passive_reference" in plan
    peak_bound = type(plan) is dict and "pointwise_terminal_voltage_limits" in plan
    bindings = (" voltage_route" if route_bound else "") + (
        " calibration_regime" if regime_bound else "") + (
        " passive_reference" if passive_bound else "")
    capture_fields = (" capture_time" if transfer else "") + bindings
    _schema(plan, plan_fields + (" path_drop_change_b_minus_a_v" if differential else "") +
            (" calibration_transfer" if transfer else "") + bindings
            + (" pointwise_terminal_voltage_limits" if peak_bound else ""))
    _schema(cal, "configuration_sha256 calibration_capture_sha256 landmarks" + capture_fields)
    _schema(trace, "configuration_sha256 measurement_capture_sha256 drive_samples reference_samples" +
            capture_fields)
    if plan["model"] not in (MODEL, DIFFERENTIAL_MODEL):
        raise ValueError("assumed measurement model was not declared")
    config = _digest(plan["configuration_sha256"])
    if cal["configuration_sha256"] != config or trace["configuration_sha256"] != config:
        raise ValueError("declared calibration and waveform configurations do not match the plan")
    acq_cal = _digest(cal["calibration_capture_sha256"])
    acq_trace = _digest(trace["measurement_capture_sha256"])
    if len({plan_sha, calibration_sha, trace_sha, acq_cal, acq_trace}) != 5:
        raise ValueError("capture lineage must identify two distinct declared original records")

    lo_a, hi_a = _interval(plan["aperture_a_s"])
    lo_b, hi_b = _interval(plan["aperture_b_s"])
    if not lo_a < hi_a <= lo_b < hi_b:
        raise ValueError("require positive, ordered, nonoverlapping apertures")
    lm_plan = plan["landmark_plan"]
    if type(lm_plan) is not dict or lm_plan.keys() not in (deskew.PLAN, deskew.PLAN | {deskew.ORDER}):
        raise ValueError("invalid frozen landmark plan fields")
    targets = [_interval(plan["target_a_v"]), _interval(plan["target_b_v"])]
    pointwise_checks = ()
    certify_failure = False
    if peak_bound:
        limits = plan["pointwise_terminal_voltage_limits"]
        gap_limit = type(limits) is dict and "inter_aperture_gap_v" in limits
        certify_failure = type(limits) is dict and "certify_fixed_time_failures" in limits
        _schema(limits, "aperture_a_v aperture_b_v" +
                (" inter_aperture_gap_v" if gap_limit else "") +
                (" certify_fixed_time_failures" if certify_failure else ""))
        if certify_failure and limits["certify_fixed_time_failures"] is not True:
            raise ValueError("fixed-time failure certificate opt-in must be true")
        pointwise_checks = [
            ("aperture_a", (lo_a, hi_a), _interval(limits["aperture_a_v"]), False),
            ("aperture_b", (lo_b, hi_b), _interval(limits["aperture_b_v"]), True),
        ]
        if gap_limit:
            if differential or hi_a == lo_b:
                raise ValueError("inter-aperture gap requires constant drop and separated apertures")
            pointwise_checks.append(("inter_aperture_gap", (hi_a, lo_b),
                                     _interval(limits["inter_aperture_gap_v"]), False))
    drop = _interval(plan["path_drop_v"])
    drift = (_interval(plan["path_drop_change_b_minus_a_v"]) if differential
             else (Fraction(0), Fraction(0)))
    tol = number(plan["max_abs_contrast_v"])
    if number(plan["max_adjacent_gap_s"]) <= 0 or tol < 0:
        raise ValueError("invalid positive gap limit or contrast tolerance")
    result = {"scope":"CONDITIONAL_ONE_CAPTURE_COMMON_OFFSET_VOLTAGE_ONLY",
              "plan_sha256":plan_sha, "calibration_sha256":calibration_sha, "trace_sha256":trace_sha,
              "calibration_capture_sha256":acq_cal, "measurement_capture_sha256":acq_trace}
    if route_bound:
        route = _check_route(plan["voltage_route"], cal["voltage_route"], trace["voltage_route"])
        result["voltage_route"] = route
        if route["status"] != "PASS":
            return {**result, "status":"HOLD", "reason":"FROZEN_VOLTAGE_ROUTE_MISMATCH"}
    if regime_bound:
        regime = _check_regime(plan["calibration_regime"], cal["calibration_regime"],
                               trace["calibration_regime"])
        result["calibration_regime"] = regime
        if regime["status"] != "PASS":
            return {**result, "status":"HOLD", "reason":"FROZEN_CALIBRATION_REGIME_MISMATCH"}
    if passive_bound:
        passive = _check_passive_reference(
            plan["passive_reference"], cal["passive_reference"], trace["passive_reference"],
            (plan_sha, calibration_sha, trace_sha, acq_cal, acq_trace),
            {"calibration": acq_cal, "trace": acq_trace}, plan.get("calibration_transfer"),
            {"calibration": cal.get("capture_time"), "trace": trace.get("capture_time")})
        result["passive_reference"] = passive
        if passive["status"] != "PASS":
            return {**result, "status":"HOLD", "reason":"PASSIVE_REFERENCE_NOT_CERTIFIED"}
    clock = deskew.audit({**plan["landmark_plan"], "landmarks":cal["landmarks"]})
    result["clock"] = clock
    if differential:
        result["declared_path_drop_change_b_minus_a_v"] = list(map(str, drift))
    if transfer:
        age = _check_transfer(plan["calibration_transfer"],cal["capture_time"],trace["capture_time"])
        result["calibration_transfer"] = age
        if age["status"] != "PASS":
            return {**result, "status":"HOLD", "reason":"CALIBRATION_TRANSFER_AGE_NOT_CERTIFIED"}
    if clock["status"] != "CONSISTENT":
        return {**result, "status":"HOLD", "reason":"NO_COMMON_LANDMARK_TRANSLATION"}
    inputs = {k:trace[k] for k in ("drive_samples","reference_samples")}
    inputs.update(max_adjacent_gap_s=plan["max_adjacent_gap_s"],offset_s=clock["common_offset_s"])
    ends = [plan["aperture_a_s"], plan["aperture_b_s"]]
    levels = [mean.audit({**inputs,"aperture_s":endpoint}) for endpoint in ends]
    joint = contrast.audit({**inputs,"aperture_a_s":ends[0],"aperture_b_s":ends[1]})
    if joint["status"] != "BOUNDED" or any(x["status"] != "BOUNDED" for x in levels):
        return {**result, "status":"HOLD", "reason":"INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT"}
    corrected = []
    for index, z in enumerate(levels):
        lo, hi = _interval(z["terminal_mean_v"], _derived)
        drift_lo, drift_hi = drift if index else (0, 0)
        corrected.append((lo-drop[1]-drift_hi, hi-drop[0]-drift_lo))
    jlo, jhi = _interval(joint["contrast_b_minus_a_v"], _derived)
    contrast_bound = jlo-drift[1], jhi-drift[0]
    budget(*contrast_bound, *[q for row in corrected for q in row])
    all_gates = [_gate(x,y) for x,y in zip(corrected,targets)]+[_gate(contrast_bound,(-tol,tol))]
    if peak_bound:
        missing_support = False
        time_shift = _interval(clock["common_offset_s"], _derived)
        parsed = [mean.arm({"samples": inputs[k], "max_adjacent_gap_s": inputs["max_adjacent_gap_s"]})
                  for k in ("drive_samples", "reference_samples")]
        peaks = {}
        for label, (a,b), target, use_drift in pointwise_checks:
            drive = mean._fragment(parsed[0], a, b)
            ref = mean._fragment(parsed[1], a-time_shift[1], b-time_shift[0])
            if drive is None or ref is None:
                missing_support = True
                all_gates.append("HOLD")
                peaks[label] = {
                    "status": "HOLD", "target_v": list(map(str, target)),
                    "reason": "INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT",
                    "missing_arms": [arm for arm, fragment in (("drive", drive), ("reference", ref))
                                     if fragment is None],
                }
                continue
            lower, upper = _pointwise_extrema(drive, ref, (a,b), time_shift)
            drift_lo, drift_hi = drift if use_drift else (0, 0)
            bound = lower[0]-drop[1]-drift_hi, upper[0]-drop[0]-drift_lo
            budget(*bound)
            gate = _gate(bound, target)
            failure = (_fixed_time_failure(drive, ref, (lower[1], upper[1]),
                                           time_shift, drop, (drift_lo, drift_hi), target)
                       if certify_failure and gate != "PASS" else None)
            if failure is not None:
                gate = "FAIL"
            all_gates.append(gate)
            peaks[label] = {
                "enclosure_v": list(map(str,bound)), "target_v": list(map(str,target)),
                "status": gate, "witness_drive_time_s": [str(lower[1]), str(upper[1])],
                "witness_offset_s": [str(lower[2]), str(upper[2])],
            }
            if failure is not None:
                peaks[label]["fixed_time_failure"] = failure
        result["pointwise_terminal_voltage"] = peaks
        if missing_support:
            result["reason"] = "INSUFFICIENT_ATTAINED_WAVEFORM_SUPPORT"
    status = "FAIL" if "FAIL" in all_gates else "HOLD" if "HOLD" in all_gates else "PASS"
    return {**result, "status":status, "level_a_v":list(map(str,corrected[0])),
            "level_b_v":list(map(str,corrected[1])),
            "contrast_b_minus_a_v":list(map(str,contrast_bound)),
            "checks":dict(zip(("level_a","level_b","contrast"),all_gates)),
            "mean_witness_offset_s":[x["offset_witness_s"] for x in levels],
            "contrast_witness_offset_s":joint["offset_witness_s"]}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","calibration","trace"):
        p.add_argument(name,type=Path)
        p.add_argument("--expected-"+name+"-sha256",required=True)
    a=p.parse_args(argv)
    try:
        args=[]
        for name in ("plan","calibration","trace"):
            with getattr(a,name).open("rb") as f:
                args.extend([f.read(MAX_BYTES+1),getattr(a,"expected_"+name+"_sha256")])
        out=audit(*args)
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError,RecursionError) as e:
        out={"status":"HOLD","reason":str(e)}
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"]=="PASS" else 2


if __name__=="__main__":
    raise SystemExit(main())
