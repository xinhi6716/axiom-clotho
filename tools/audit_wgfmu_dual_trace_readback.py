#!/usr/bin/env python3
"""Preflight a normalized B1530A/WGFMU two-channel trace export.

Not a native EasyEXPERT parser. The operator must verify the native result,
the normalization mapping and time roles against the installed export path.
Manifest: {"native_result_sha256":"...", "channels":[
 {"channel_id":"CH1","time_role":"START","clock_id":"C1","quantities":["DRIVE_V"]},
 {"channel_id":"CH2","time_role":"CENTER","clock_id":"C2",
  "quantities":["REFERENCE_V","RETURN_I"]}]}
The manifest's native result digest identifies declared provenance; native
bytes are not inspected. Pin manifest and CSV bytes independently.

CSV header: channel_id,event_index,time_s,aperture_s,quantity,value_si,status.
DRIVE_V and REFERENCE_V are measured node voltages in V (not commands);
RETURN_I is signed current in A (not sign-corrected here). The time role is
START, CENTER, or END for the complete positive integration aperture, with
both time and aperture in seconds. Use exact decimal or rational encodings,
not exponents. Indices and timestamps rise strictly between events within
each channel. Within one channel, rows at the same event index must share
time and aperture but may measure different quantities. Channel rows can
be interleaved; do not infer correspondence from row number. CLIPPED and
INVALID may keep an original value or a blank; either makes the receipt HOLD.
Every observed channel event must contain its own full declared quantity roster:
a quantity present only at a different event cannot satisfy that roster. HOLD
lists the exact missing quantities without filling or pairing them. Event index
gaps alone do not identify wholly unobserved events. Optionally supply a
separately frozen, independently pinned roster JSON:
{"expected_events":{"CH1":[3,4],"CH2":[11,13]}}. Its event indices must be
assigned by the acquisition plan's normalization, preserving e.g. distinct
pattern cycles and loops rather than pooling recurring names. Missing whole
events and unexpected events cause HOLD; neither means that a physical
acquisition was or was not executed. Expected entries never become samples.
For admission to one frozen interpretation, the roster can include
"expected_channel_layout": {"CH1":{"time_role":"START","clock_id":"C1",
"quantities":["DRIVE_V"]},"CH2":{"time_role":"CENTER","clock_id":"C2",
"quantities":["REFERENCE_V","RETURN_I"]}}. The strict gate requires this
binding; it does not require knowing a post-run native digest beforehand.
Quantity ordering is immaterial. Matching clock labels are declarations,
not proof of synchronization or native point counts within one event.
An independently planned integration duration can also be checked using the
optional "expected_aperture_bounds_s" field in the frozen roster, e.g.
{"CH1":{"3":["0.000004","0.000006"],"4":["1/200000","1/200000"]},
 "CH2":{"11":["1/250000","1/250000"],"13":["0.000003","0.000005"]}}.
Give one positive, inclusive exact [lower, upper] interval in seconds per
expected channel/event. An absent event is reported as missing, not as a
duration mismatch. This checks the normalized duration declaration only, not
the native integration kernel, realized timing, or inter-channel alignment.
"""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields


MAX_MANIFEST_BYTES = 16_384
MAX_CSV_BYTES = 1_500_000
MAX_ROSTER_BYTES = 200_000
MAX_ROWS = 10_000
HEADER = ("channel_id", "event_index", "time_s", "aperture_s", "quantity",
          "value_si", "status")
PORT = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
INDEX = re.compile(r"(?:0|[1-9][0-9]{0,9})\Z")
ROLES = {"START", "CENTER", "END"}
QUANTITIES = {frozenset({"DRIVE_V"}), frozenset({"REFERENCE_V", "RETURN_I"})}
FLAGS = {"OK", "CLIPPED", "INVALID"}


def _pin(raw, digest, limit, subject):
    if type(raw) is not bytes or not 0 < len(raw) <= limit:
        raise ValueError(f"{subject} size outside allowed range")
    if type(digest) is not str or not HEX.fullmatch(digest) or sha256(raw).hexdigest() != digest:
        raise ValueError(f"{subject} SHA-256 mismatch")


def _port(value):
    if type(value) is not str or not PORT.fullmatch(value):
        raise ValueError("invalid channel or clock ID")
    return value


def _manifest(raw):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(obj) is not dict or obj.keys() != {"native_result_sha256", "channels"}:
        raise ValueError("invalid readback manifest")
    digest, rows = obj["native_result_sha256"], obj["channels"]
    if type(digest) is not str or not HEX.fullmatch(digest) or type(rows) is not list or len(rows) != 2:
        raise ValueError("expected native provenance digest and two declared channels")
    channels = {}
    combinations = set()
    for row in rows:
        if type(row) is not dict or row.keys() != {"channel_id", "time_role", "clock_id", "quantities"}:
            raise ValueError("invalid channel declaration")
        chan, clock = map(_port, (row["channel_id"], row["clock_id"]))
        role, quantities = row["time_role"], row["quantities"]
        if chan in channels or type(role) is not str or role not in ROLES:
            raise ValueError("duplicate channel or unknown timestamp role")
        if type(quantities) is not list or any(type(q) is not str for q in quantities):
            raise ValueError("expected channel measurement quantities")
        labels = frozenset(quantities)
        if len(quantities) != len(labels) or labels not in QUANTITIES or labels in combinations:
            raise ValueError("drive and return quantities must be assigned to distinct channels")
        combinations.add(labels)
        channels[chan] = {"channel_id": chan, "clock_id": clock, "time_role": role,
                          "quantities": sorted(quantities), "events": []}
    return digest, channels


def _roster(raw, channels, *, require_channel_layout, require_aperture_bounds):
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if (type(obj) is not dict or "expected_events" not in obj
            or obj.keys() - {"expected_events", "expected_channel_layout", "expected_aperture_bounds_s"}):
        raise ValueError("invalid frozen event roster")
    bound = "expected_channel_layout" in obj
    if require_channel_layout and not bound:
        raise ValueError("strict roster requires frozen channel layout")
    if bound:
        layout = obj["expected_channel_layout"]
        if type(layout) is not dict or layout.keys() != channels.keys():
            raise ValueError("frozen channel layout must name both declared channels exactly")
        for chan, expected in layout.items():
            if type(expected) is not dict or expected.keys() != {"time_role", "clock_id", "quantities"}:
                raise ValueError("invalid frozen channel layout declaration")
            quantities = expected["quantities"]
            actual = channels[chan]
            if (type(quantities) is not list or any(type(q) is not str for q in quantities)
                    or sorted(quantities) != actual["quantities"]
                    or expected["clock_id"] != actual["clock_id"]
                    or expected["time_role"] != actual["time_role"]):
                raise ValueError(f"manifest contradicts frozen channel layout for {chan!r}")
    expected = obj["expected_events"]
    if type(expected) is not dict or expected.keys() != channels.keys():
        raise ValueError("frozen event roster must name both declared channels exactly")
    for indices in expected.values():
        if (type(indices) is not list or not indices
                or any(type(index) is not int or not 0 <= index <= 9_999_999_999 for index in indices)
                or any(a >= b for a, b in zip(indices, indices[1:]))):
            raise ValueError("frozen event indices must be strictly increasing bounded integers")
    if sum(len(indices) * len(channels[chan]["quantities"])
           for chan, indices in expected.items()) > MAX_ROWS:
        raise ValueError("frozen event roster exceeds sample-row capacity")
    apertures = None
    if "expected_aperture_bounds_s" in obj:
        raw_bounds = obj["expected_aperture_bounds_s"]
        if type(raw_bounds) is not dict or raw_bounds.keys() != expected.keys():
            raise ValueError("frozen aperture bounds must name both declared channels exactly")
        apertures = {}
        for chan, indices in expected.items():
            channel_bounds = raw_bounds[chan]
            if type(channel_bounds) is not dict or channel_bounds.keys() != {str(i) for i in indices}:
                raise ValueError(f"frozen aperture bounds must cover the exact event roster for {chan!r}")
            apertures[chan] = {}
            for index in indices:
                row = channel_bounds[str(index)]
                if type(row) is not list or len(row) != 2:
                    raise ValueError("expected frozen aperture [lower, upper] in seconds")
                lower, upper = map(number, row)
                if not 0 < lower <= upper:
                    raise ValueError("expected positive ordered frozen aperture bounds")
                apertures[chan][index] = lower, upper
    elif require_aperture_bounds:
        raise ValueError("strict aperture check requires frozen aperture bounds")
    return expected, bound, apertures


def _events(raw, channels, *, require_global_quantities):
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(reader, [])) != HEADER:
        raise ValueError("CSV does not have the normalized trace header")
    last = {}
    seen = {key: set() for key in channels}
    counts = {flag: 0 for flag in sorted(FLAGS)}
    for i, row in enumerate(reader, 1):
        if i > MAX_ROWS or len(row) != len(HEADER):
            raise ValueError("CSV row count or width is invalid")
        chan, raw_index, stamp, aperture, quantity, raw_value, status = row
        if chan not in channels or quantity not in channels[chan]["quantities"]:
            raise ValueError("sample quantity is not assigned to that channel")
        if status not in FLAGS or not INDEX.fullmatch(raw_index):
            raise ValueError("invalid sample status or event index")
        index, t, a = int(raw_index), number(stamp), number(aperture)
        if a <= 0:
            raise ValueError("expected positive measured integration aperture")
        value = None if raw_value == "" and status != "OK" else str(number(raw_value))
        state = last.get(chan)
        if state is None or index != state[0]:
            if state is not None and (index <= state[0] or t <= state[1]):
                raise ValueError("channel event index and timestamp must strictly increase")
            event = {"event_index": index, "time_s": str(t), "aperture_s": str(a),
                     "values_si": {}, "statuses": {}}
            channels[chan]["events"].append(event)
            last[chan] = index, t, a, event
        else:
            _, previous_t, previous_a, event = state
            if t != previous_t or a != previous_a or quantity in event["values_si"]:
                raise ValueError("inconsistent or duplicate channel event sample")
        event["values_si"][quantity] = value
        event["statuses"][quantity] = status
        counts[status] += 1
        seen[chan].add(quantity)
    if require_global_quantities and any(set(obj["quantities"]) != seen[c] for c, obj in channels.items()):
        raise ValueError("missing declared measurement quantity")
    return counts


def audit(manifest_bytes, expected_manifest_sha256, csv_bytes, expected_csv_sha256, *,
          roster_bytes=None, expected_roster_sha256=None, require_channel_layout=False,
          require_aperture_bounds=False):
    _pin(manifest_bytes, expected_manifest_sha256, MAX_MANIFEST_BYTES, "manifest")
    _pin(csv_bytes, expected_csv_sha256, MAX_CSV_BYTES, "CSV")
    roster_requested = roster_bytes is not None or expected_roster_sha256 is not None
    if require_channel_layout and not roster_requested:
        raise ValueError("strict roster requires a frozen event roster and channel layout")
    if require_aperture_bounds and not roster_requested:
        raise ValueError("strict aperture check requires a frozen event roster with aperture bounds")
    if roster_requested:
        _pin(roster_bytes, expected_roster_sha256, MAX_ROSTER_BYTES, "frozen event roster")
        if expected_roster_sha256 in {expected_manifest_sha256, expected_csv_sha256}:
            raise ValueError("event roster, manifest and CSV must identify distinct bytes")
    if expected_csv_sha256 == expected_manifest_sha256:
        raise ValueError("manifest and CSV must identify distinct bytes")
    try:
        native_digest, channels = _manifest(manifest_bytes)
        if native_digest in {expected_csv_sha256, expected_manifest_sha256, expected_roster_sha256}:
            raise ValueError("native result must not alias normalized CSV, manifest or event roster")
        expected, layout_bound, apertures = (
            _roster(roster_bytes, channels, require_channel_layout=require_channel_layout,
                    require_aperture_bounds=require_aperture_bounds)
            if roster_requested else (None, False, None))
        counts = _events(csv_bytes, channels, require_global_quantities=not roster_requested)
    except csv.Error as exc:
        raise ValueError("malformed normalized CSV") from exc
    incomplete = [
        {"channel_id": chan, "event_index": event["event_index"], "missing_quantities": missing}
        for chan, channel in sorted(channels.items())
        for event in channel["events"]
        if (missing := sorted(set(channel["quantities"]) - event["values_si"].keys()))
    ]
    missing, unexpected = [], []
    if expected is not None:
        for chan, indices in sorted(expected.items()):
            found = {event["event_index"] for event in channels[chan]["events"]}
            missing.extend({"channel_id": chan, "event_index": index}
                           for index in sorted(set(indices) - found))
            unexpected.extend({"channel_id": chan, "event_index": index}
                              for index in sorted(found - set(indices)))
    aperture_mismatches = []
    checked_apertures = 0
    if apertures is not None:
        for chan, channel in sorted(channels.items()):
            for event in channel["events"]:
                index = event["event_index"]
                bounds = apertures[chan].get(index)
                if bounds is None:
                    continue
                checked_apertures += 1
                declared = Fraction(event["aperture_s"])
                if not bounds[0] <= declared <= bounds[1]:
                    aperture_mismatches.append(
                        {"channel_id": chan, "event_index": index, "declared_aperture_s": str(declared),
                         "expected_aperture_bounds_s": list(map(str, bounds))})
    report = {
        "status": ("HOLD" if incomplete or missing or unexpected or aperture_mismatches
                   or counts["CLIPPED"] or counts["INVALID"] else "PASS"),
        "scope": "DECLARED_NORMALIZED_TRACE_STRUCTURE_ONLY_NO_CLOCK_OR_PHYSICAL_VALIDATION",
        "manifest_sha256": expected_manifest_sha256,
        "csv_sha256": expected_csv_sha256,
        "declared_native_result_sha256": native_digest,
        "sample_counts": counts,
        "incomplete_events": incomplete,
        "channels": list(channels.values()),
    }
    if expected is not None:
        report.update(expected_roster_sha256=expected_roster_sha256,
                      expected_event_count=sum(map(len, expected.values())),
                      missing_events=missing, unexpected_events=unexpected)
    if layout_bound:
        report["frozen_channel_layout_verified"] = True
    if apertures is not None:
        report.update(checked_aperture_count=checked_apertures, aperture_mismatches=aperture_mismatches)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--expected-manifest-sha256", required=True)
    p.add_argument("--expected-csv-sha256", required=True)
    p.add_argument("--roster", type=Path, help="independently frozen channel event roster JSON")
    p.add_argument("--expected-roster-sha256")
    p.add_argument("--require-channel-layout", action="store_true",
                   help="require externally pinned expected_channel_layout in the event roster")
    p.add_argument("--require-aperture-bounds", action="store_true",
                   help="require externally pinned expected_aperture_bounds_s in the event roster")
    args = p.parse_args(argv)
    try:
        if (args.roster is None) != (args.expected_roster_sha256 is None):
            raise ValueError("--roster and --expected-roster-sha256 must be supplied together")
        roster = None
        if args.roster is not None:
            with args.roster.open("rb") as f:
                roster = f.read(MAX_ROSTER_BYTES+1)
        with args.manifest.open("rb") as m, args.csv.open("rb") as c:
            out = audit(m.read(MAX_MANIFEST_BYTES+1), args.expected_manifest_sha256,
                        c.read(MAX_CSV_BYTES+1), args.expected_csv_sha256,
                        roster_bytes=roster, expected_roster_sha256=args.expected_roster_sha256,
                        require_channel_layout=args.require_channel_layout,
                        require_aperture_bounds=args.require_aperture_bounds)
    except (OSError, ValueError, RecursionError) as exc:
        out = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
