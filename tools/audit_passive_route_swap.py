#!/usr/bin/env python3
"""Check a reciprocal timing correction on repeatable passive edges only.

The declared model is d_ab = tau + delta + b_ab and d_ba = tau - delta + b_ba.
The same physical contrast tau and fixed additive route difference delta must
apply to both arms. Only the independently frozen residual intervals bound the
remaining error. Freeze the exact scope of those bounds before acquisition.
The held passive reference checks consistency, not stability,
hardware calibration, acquisition independence, or a valid slot/capture label.
Configuration IDs must describe the actual stimulus, signal path, loading,
filter, marker definition and reference plane; this tool cannot observe those.
A waveform_scope receipt can compare the independently declared, pinned
role-waveform class, marker definition and reference-plane tokens against
all four captures. Matching tokens are provenance checks, not a comparison
of actual waveform bytes or evidence of physical transfer. Use
--require-waveform-scope to block a result on legacy receipts without them.
Never apply this algebra to two stochastic switching events.

NIST describes the symmetry prerequisite in two-way time transfer (an analogy,
not instrument validation): https://tf.nist.gov/time/twoway.htm
Keysight cautions that actual skew can change with probe cable bending:
https://helpfiles.keysight.com/scopes/FlexDCA-UG/Content/Topics/Channels/advanced-elect-diff-setup.htm
"""
import argparse
from fractions import Fraction
import hashlib
import json
import re
import sys

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from .audit_route_analog_latency_contrast import identifier, interval, sign
else:
    from audit_paired_current_dwell import number, unique_fields
    from audit_route_analog_latency_contrast import identifier, interval, sign

MODEL = "REPEATABLE_PASSIVE_EDGE_FIXED_RECIPROCAL_ROUTE_DELAY"
MAX_BYTES = 16000


def fields(obj, names):
    if type(obj) is not dict or obj.keys() != set(names.split()):
        raise ValueError("invalid fields in passive route-swap receipt")


def read_pair(obj, clock, seen):
    fields(obj, "fixture_id setup_id ab ba")
    fixture = identifier(obj["fixture_id"])
    setup = identifier(obj["setup_id"])
    assignments, contrasts = [], []
    for arm in ("ab", "ba"):
        capture = obj[arm]
        fields(capture, "capture_id x y")
        capture_id = identifier(capture["capture_id"])
        if capture_id in seen:
            raise ValueError("frozen and observed capture identities must be distinct")
        seen.add(capture_id)
        routes, observed = [], []
        for role in ("x", "y"):
            mark = capture[role]
            fields(mark, "role route_id configuration_id clock_id observed_marker_s")
            if mark["role"] != role:
                raise ValueError("marker role does not match slot")
            if identifier(mark["clock_id"]) != clock:
                raise ValueError("all markers must have the pinned common timebase")
            routes.append((identifier(mark["route_id"]), identifier(mark["configuration_id"])))
            observed.append(number(mark["observed_marker_s"]))
        assignments.append(tuple(routes))
        contrasts.append(observed[1] - observed[0])
    if assignments[0][0][0] == assignments[0][1][0]:
        raise ValueError("reciprocal exchange requires distinct physical routes")
    if assignments[1] != assignments[0][::-1]:
        raise ValueError("reciprocal exchange must swap exact route/configuration keys")
    return fixture, setup, assignments[0], contrasts


def support(contrasts, residuals):
    half = Fraction(1, 2)
    center = sum(contrasts) * half
    (a0, a1), (b0, b1) = residuals
    return center, (center - (a1 + b1) * half, center - (a0 + b0) * half)


def check_waveform_scope(obj, capture_ids, required):
    if "waveform_scope" not in obj:
        return "NOT_VERIFIED", ["WAVEFORM_SCOPE_MISSING"] if required else []
    scope = obj["waveform_scope"]
    fields(scope, "frozen held_ab held_ba target_ab target_ba")
    expected = None
    mismatch = False
    for slot, capture_id in zip(("frozen", "held_ab", "held_ba", "target_ab", "target_ba"),
                                capture_ids):
        record = scope[slot]
        fields(record, "capture_id x_waveform_class_sha256 y_waveform_class_sha256 "
                       "marker_definition_sha256 reference_plane_sha256")
        if identifier(record["capture_id"]) != capture_id:
            raise ValueError("waveform evidence capture identity does not match its pinned slot")
        keys = tuple(record[k] for k in ("x_waveform_class_sha256", "y_waveform_class_sha256",
                                       "marker_definition_sha256", "reference_plane_sha256"))
        if any(type(digest) is not str or not re.fullmatch(r"[a-f0-9]{64}", digest)
               for digest in keys):
            raise ValueError("expected lowercase SHA-256 waveform scope digests")
        if expected is None:
            expected = keys
        elif keys != expected:
            mismatch = True
    return ("DECLARATIONS_MISMATCH", ["WAVEFORM_SCOPE_MISMATCH"]) if mismatch else (
        "DECLARED_SCOPE_MATCH", [])


def audit(obj, *, require_waveform_scope=False):
    names = "model common_clock_id frozen held target"
    if type(obj) is dict and "waveform_scope" in obj:
        names += " waveform_scope"
    fields(obj, names)
    if obj["model"] != MODEL:
        raise ValueError("repeatable passive-edge model must be explicitly declared")
    clock = identifier(obj["common_clock_id"])
    frozen = obj["frozen"]
    fields(frozen, "capture_id setup_id clock_id ab_x ab_y ab_residual_s ba_residual_s "
                   "held_reference_y_minus_x_s")
    frozen_setup = identifier(frozen["setup_id"])
    if identifier(frozen["clock_id"]) != clock:
        raise ValueError("receipt clock does not match frozen residual-bound scope")
    frozen_keys = []
    for slot in ("ab_x", "ab_y"):
        row = frozen[slot]
        fields(row, "route_id configuration_id")
        frozen_keys.append((identifier(row["route_id"]), identifier(row["configuration_id"])))
    if frozen_keys[0][0] == frozen_keys[1][0]:
        raise ValueError("frozen scope requires distinct physical routes")
    seen = {identifier(frozen["capture_id"])}
    errors = [interval(frozen[k]) for k in ("ab_residual_s", "ba_residual_s")]
    ref_lo, ref_hi = interval(frozen["held_reference_y_minus_x_s"])
    hold_fixture, hold_setup, hold_assignment, hold = read_pair(obj["held"], clock, seen)
    use_fixture, use_setup, use_assignment, use = read_pair(obj["target"], clock, seen)
    if hold_fixture == use_fixture:
        raise ValueError("held reference and target fixture identities must be distinct")
    if hold_setup != use_setup or hold_assignment != use_assignment:
        raise ValueError("held and target must share exact setup and oriented route keys")
    if hold_setup != frozen_setup or hold_assignment != tuple(frozen_keys):
        raise ValueError("observed assignments do not match frozen residual-bound scope")
    waveform_status, waveform_checks = check_waveform_scope(
        obj, [frozen["capture_id"], obj["held"]["ab"]["capture_id"],
              obj["held"]["ba"]["capture_id"], obj["target"]["ab"]["capture_id"],
              obj["target"]["ba"]["capture_id"]], require_waveform_scope)
    _, (lo, hi) = support(hold, errors)
    if ref_hi < lo or ref_lo > hi:
        checks = ["HELD_REFERENCE_CONTRADICTS_RECIPROCITY_SUPPORT"]
    elif not (lo <= ref_lo and ref_hi <= hi):
        checks = ["HELD_REFERENCE_ONLY_PARTIALLY_COMPATIBLE"]
    else:
        checks = []
    checks.extend(waveform_checks)
    out = {
        "scope": MODEL,
        "waveform_scope_status": waveform_status,
        "held_y_minus_x_s": [str(lo), str(hi)],
        "target_observed_ab_y_minus_x_s": str(use[0]),
        "target_observed_ba_y_minus_x_s": str(use[1]),
        "target_balanced_y_minus_x_s": None,
        "target_conditional_y_minus_x_s": None,
        "target_conditional_order": None,
        "holds": checks,
    }
    if not checks:
        center, (lo, hi) = support(use, errors)
        out.update(target_balanced_y_minus_x_s=str(center),
                   target_conditional_y_minus_x_s=[str(lo), str(hi)],
                   target_conditional_order=sign(lo, hi))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True, help="independently pinned receipt SHA-256")
    parser.add_argument("--require-waveform-scope", action="store_true",
                        help="withhold correction unless capture-bound declarations match")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if not raw or len(raw) > MAX_BYTES:
            raise ValueError("expected a bounded nonempty receipt")
        if not re.fullmatch(r"[a-f0-9]{64}", args.sha256) or (
                hashlib.sha256(raw).hexdigest() != args.sha256):
            raise ValueError("receipt SHA-256 does not match")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields),
                    require_waveform_scope=args.require_waveform_scope)
    except (ValueError, RecursionError) as exc:
        print(f"passive route-swap unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(bool(out["holds"]))


if __name__ == "__main__":
    raise SystemExit(main())
