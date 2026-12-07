#!/usr/bin/env python3
"""Reconcile a WGFMU point-retrieval plan with the declared responses.

This is an offline receipt check, not an instrument caller or native parser.
Plan JSON has axes [{"axis_id": "...", "available_length": N,
"required_ranges": [[begin, end_exclusive], ...]}], and requests
[{"call_id": "...", "axis_id": "...", "first_index": i, "requested_rows": n}].
Receipts JSON has responses [{"call_id": "...", "axis_id": "...",
"first_returned_index": i, "returned_rows": n, "status": "RETRIEVED"}].
A FAILED response has zero rows and null first_returned_index.

The intended count is min(requested_rows, frozen_available_length - first_index).
See Keysight B1530A User's Guide Ed.8, pp. 4-35/36 and 4-41:
https://www.keysight.com.cn/cn/zh/assets/9018-01706/user-manuals/9018-01706.pdf#page=111
The returned ledger must not infer first index or row count from the request
or buffer capacity. Only verified response spans cover required ranges.
Optionally pin a separately preserved point ledger with JSON rows
[{"call_id":"...", "axis_id":"...", "native_index": i}]. Each index
must occur exactly once per retrieved call in that call's declared span.
Preserve returned indices, never regenerate them from requested ranges or
row order. A missing, duplicate, wrong-axis, or out-of-span point quarantines
its entire call from verified clipping and required-range coverage. Across
distinct calls repeated requests may intentionally overlap; independent
consistent calls still contribute coverage.
Point evidence is also checked against its frozen request independently
of the projected response. Reports distinguish points on the wrong plan
axis, index outside the planned clipped span, and (when required) incorrect
ordinal/index placement against the frozen span. An absent or internally
consistent but shifted response projection cannot suppress these checks.
Plan consistency alone cannot supply a missing response or establish delivery.
A separately pinned native-status ledger can use {"results": [{"call_id":
"...", "axis_id": "...", "outcome": "OK"}]}. A verified adapter preserves
and classifies the actual status: OK, RANGE_CLIPPED, ERROR, or OTHER_WARNING.
Exact untruncated spans require OK; planned tail truncation requires
RANGE_CLIPPED; a failed response requires ERROR but remains HOLD. Do not
infer native status from returned length or treat these categories as
vendor error codes. In strict mode missing or inconsistent status evidence
cannot contribute coverage.
A plan with require_call_evidence set to true requires both separately pinned
point and native-status ledgers. Omitting a ledger then withholds all verified
coverage and clipping instead of silently falling back to response spans.
For plans with require_axis_availability set to true, a separately pinned
availability ledger {"axes": [{"axis_id":"...", "available_length": N}]}
must record the adapter-observed index-space length per frozen axis. Missing
or mismatched axes cannot contribute coverage, even when response and status
ledgers are mutually consistent. The adapter must preserve the reported scope
size, not derive it from requests, delivered rows, or required ranges.
A plan with acquisition_context_sha256 and require_call_evidence=true binds
responses and every supplied ledger to the declared acquisition digest and
exact frozen plan digest. Distinct pins alone do not rule out swapping artifacts
from repeated runs with identical axes and call IDs. A missing or mismatched
binding withholds all coverage; the auditor does not attest the acquisition.
A strict plan can require_point_ordinals=true when its adapter contract
independently records each returned point's zero-based call_row_ordinal
before serialization and declares contiguous ascending native-index
placement within each call. Multiset agreement alone can miss swapped
positions. This checks declared ordinal/index agreement, not the vendor's
ABI, the execution order across calls, or physical sampling chronology.
A context-bound plan can require_attempt_identity=true. The response, native
status and every captured point must carry an attempt_id assigned to the
actual adapter invocation before projection into the ledgers, not synthesized
from the plan's call_id, response range or file position. One attempt token
cannot account for distinct planned calls, even when their ranges overlap.
Conflicting tokens or reused tokens quarantine implicated calls. This proves
declared attempt-lineage consistency, not unique actual executions.
A stricter plan can set require_frozen_attempt_ids=true and preassign a
distinct expected_attempt_id to every request before invocation. Each ledger
must carry the independently recorded invocation token, not copy it from
the plan. This catches a retry that is consistently projected in all ledgers
but was not the specific planned attempt. A mismatched token withholds only
the implicated call, independently of the existing token-reuse quarantine.
An attempt-bound plan may require_invoked_request=true. The native-status
ledger then must preserve invoked_request with the actual first_index
and requested_rows passed on entry to that invocation, before any native
output can replace the count. Do not reconstruct invocation arguments
from the plan, response span or clipped length: different requested counts
can produce identical clipped point bytes and status. Missing or mismatched
arguments withhold the implicated call, not independently verified calls.
A pinned native row still has checkable axis and entry arguments when the
response projection is missing. The expected outcome is then unassigned
(reported as JSON null on an axis disagreement), and the native return count
cannot be compared for exact equality with an absent projected count.
This checks the declared entry-argument evidence, not an ABI or hardware call.
A plan with that invocation policy may require_native_return_count=true.
For a retrieved call, the same attempt-bound native-status ledger then
must also preserve native_returned_rows captured upon native return,
before adapter postprocessing. A matching status class and verified
extracted point bytes cannot establish that native amount. Missing or
different counts prevent that call from contributing coverage.
If the projection is absent, clean distinct point captures for the same
frozen invocation and attempt can still disprove a declared smaller
native-return count. When the frozen ordinal policy applies, a clean capture
at zero-based position k can also disprove a native count below k+1 even if
earlier captures are absent. The ordinal conflict is reported separately only
if the distinct-capture count does not already contradict the declaration.
With separately frozen attempt IDs and both ledgers bound to those IDs,
either successful native label can support a lower-bound contradiction
without inferring the projected status. Missing or unqualified availability
does not invalidate a lower bound from an independently qualified point
inside that frozen invocation. Legacy plans without frozen IDs
still require the success label to match the planned span shape.
These are lower bounds only: agreement does not
prove cardinality, fill the missing response, or earn coverage. Independently,
a successful same-attempt native result cannot be reconciled with this plan
if its declared count exceeds the frozen request's available span. A missing
projection, an agreeing projected count, or a projected count disagreement
does not replace that ceiling check. Either successful native status label
suffices for the ceiling; an absent projection leaves the expected status
unassigned. If the plan freezes attempt IDs, a uniquely matching native
token and qualified native/availability bindings can prove the ceiling even
when a different capture or projection is quarantined. Without frozen
attempt IDs, the cross-ledger attempt and source checks still apply.
The available-span ceiling still requires a declared availability gate to
pass. If that gate fails, independently qualified native evidence can
still expose the weaker impossibility of returning more rows than the
actual invoked request asked for. This invocation-only ceiling is reported
separately and does not resolve availability. The count is a captured
declaration, not a claim about hardware behavior
or vendor API semantics; failed calls never earn coverage.
When plans require frozen attempt IDs and captured native counts, a separately
SHA-pinned optional projection-count ledger can preserve inclusive
min_returned_rows and/or max_returned_rows from a bounded extraction. It uses
the same context and plan bindings, with a bounds array containing call_id,
axis_id, attempt_id and any required axis_source_sha256. Null is not a bound:
omit an unasserted side. A qualified bracket may contradict a qualified
successful exact native count for that invocation; a non-conflict asserts
neither equality nor delivery. A qualified upper bracket may also contradict
the count or ordinal extent of separately qualified sparse point captures
without relying on native status or a complete response. A qualified lower
bracket cannot exceed the actual invoked request's row capacity, even if
the exact native count was not independently preserved. This checks only
arguments from the bound invocation, not availability or native success.
When separately qualified observed axis availability clips that invocation,
the tighter capacity can also contradict a lower bracket, without inferring
a successful invocation or exact return count.
Neither source can fill delivery gaps. The bracket never replaces the response, captures,
status, or availability ledgers and need not enumerate every call. Bounds
are declared evidence, not assumptions about truncation or hardware.
A plan with require_axis_source_binding=true additionally freezes a distinct
axis_source_sha256 per axis: a digest of an independently defined acquisition
stream descriptor (capture/trace/physical channel and returned quantity).
Responses, status, individual points and any availability rows must preserve
the observed stream digest from the adapter, not copy it from the plan or axis
label. Matching counts, labels and attempt tokens can otherwise certify a
whole substituted stream. Missing or wrong source claims quarantine only the
affected call or availability axis. These are declared bindings, not proof
that the adapter observed the correct channel or retained authentic values.
A source-bound plan can also pin point_manifest_sha256, an independent
immutable acquisition snapshot of per-index record digests. The manifest
contains acquisition_context_sha256 and rows with axis_id, native_index,
axis_source_sha256 and record_sha256 (over agreed canonical native record
bytes, not request labels). Every point receipt then requires its observed
record_sha256; wrong or missing content quarantines the implicated call.
The manifest has no plan digest, because the frozen plan already hashes it.
This is a declaration-only digest comparison unless the plan additionally
pins require_point_record_bytes=true. That mode requires each returned row
to supply a nonempty, bounded opaque record as canonical standard base64
in record_bytes_b64. The tool hashes the decoded bytes itself, checking
against the frozen index digest and any optional record_sha256 echo. A
malformed, missing or mismatching record quarantines its call. This checks
supplied bytes and labels, not signal semantics, adapter fidelity or
physical acquisition.
"""
import argparse
import base64
import binascii
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 1_000_000
MAX_ITEMS = 10_000
MAX_RECORD_BYTES = 4096
MAX_BOUND = 10_000_000_000
IDENTITY = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _object(value, keys, label):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"invalid {label} fields")
    return value


def _sequence(value, label, minimum=0):
    if type(value) is not list or not minimum <= len(value) <= MAX_ITEMS:
        raise ValueError(f"invalid {label} roster")
    return value


def _id(key):
    if type(key) is not str or not IDENTITY.fullmatch(key):
        raise ValueError("invalid identity")
    return key


def _int(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError("index or length outside allowed range")
    return value


def _pinned(raw, digest):
    if (type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES or
            type(digest) is not str or not DIGEST.fullmatch(digest) or
            hashlib.sha256(raw).hexdigest() != digest):
        raise ValueError("frozen JSON size or external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _read_plan(payload):
    flags = {"require_axis_availability", "require_call_evidence", "require_point_ordinals",
             "require_attempt_identity", "require_axis_source_binding", "require_point_record_bytes",
             "require_invoked_request", "require_native_return_count", "require_frozen_attempt_ids"}
    declared = flags.intersection(payload) if type(payload) is dict else set()
    context_field = "acquisition_context_sha256"
    has_context = type(payload) is dict and context_field in payload
    manifest_field = "point_manifest_sha256"
    has_manifest = type(payload) is dict and manifest_field in payload
    _object(payload, {"axes", "requests"} | declared |
            ({context_field} if has_context else set()) |
            ({manifest_field} if has_manifest else set()), "plan")
    context = payload.get(context_field)
    if has_context and (type(context) is not str or not DIGEST.fullmatch(context) or
                        "require_call_evidence" not in declared):
        raise ValueError("acquisition context needs a SHA-256 and frozen call evidence")
    for flag in sorted(declared):
        if payload[flag] is not True:
            raise ValueError(f"{flag} must be true when present")
    if "require_point_ordinals" in declared and "require_call_evidence" not in declared:
        raise ValueError("point ordinals need frozen call evidence")
    if "require_attempt_identity" in declared and not has_context:
        raise ValueError("attempt identity needs a frozen acquisition context")
    frozen_attempts = "require_frozen_attempt_ids" in declared
    if frozen_attempts and "require_attempt_identity" not in declared:
        raise ValueError("frozen attempt IDs need strict attempt identity")
    if "require_invoked_request" in declared and "require_attempt_identity" not in declared:
        raise ValueError("invoked request needs strict attempt identity")
    if "require_native_return_count" in declared and "require_invoked_request" not in declared:
        raise ValueError("native return count needs strict invoked request")
    source_bound = "require_axis_source_binding" in declared
    if source_bound and "require_attempt_identity" not in declared:
        raise ValueError("axis source binding needs strict attempt identity")
    axes, requests, interval_count = {}, {}, 0
    expected_sources, assigned_sources = {}, set()
    for axis in _sequence(payload["axes"], "axis", 1):
        _object(axis, {"axis_id","available_length","required_ranges"} |
                ({"axis_source_sha256"} if source_bound else set()), "axis")
        key = _id(axis["axis_id"])
        if key in axes:
            raise ValueError("duplicate frozen axis")
        if source_bound:
            source = _source_digest(axis["axis_source_sha256"])
            if source in assigned_sources or source == context:
                raise ValueError("frozen axis sources must be distinct from one another and context")
            expected_sources[key] = source
            assigned_sources.add(source)
        size = _int(axis["available_length"], 1, MAX_BOUND)
        required = []
        for pair in _sequence(axis["required_ranges"], "required range", 1):
            interval_count += 1
            if interval_count > MAX_ITEMS:
                raise ValueError("required interval budget exceeded")
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("invalid required half-open range")
            begin, end = _int(pair[0],0,size-1), _int(pair[1],1,size)
            if begin >= end or (required and begin < required[-1][1]):
                raise ValueError("required ranges must be ordered and nonoverlapping")
            required.append((begin,end))
        axes[key] = (size,required)
    expected_attempts, assigned_attempts = {}, set()
    for request in _sequence(payload["requests"], "request",1):
        _object(request, {"call_id","axis_id","first_index","requested_rows"} |
                ({"expected_attempt_id"} if frozen_attempts else set()), "request")
        call, axis = _id(request["call_id"]), _id(request["axis_id"])
        if call in requests or axis not in axes:
            raise ValueError("duplicate request or unknown frozen axis")
        size,_ = axes[axis]
        begin = _int(request["first_index"],0,size-1)
        count = _int(request["requested_rows"],1,MAX_BOUND)
        requests[call]=(axis,begin,count,min(count,size-begin))
        if frozen_attempts:
            attempt = _id(request["expected_attempt_id"])
            if attempt in assigned_attempts:
                raise ValueError("duplicate frozen attempt identity")
            expected_attempts[call] = attempt
            assigned_attempts.add(attempt)
    manifest_pin = None
    if has_manifest:
        if not source_bound:
            raise ValueError("point manifest needs frozen axis source binding")
        manifest_pin = _source_digest(payload[manifest_field])
        if manifest_pin == context or manifest_pin in assigned_sources:
            raise ValueError("point manifest must have a distinct evidence identity")
    if "require_point_record_bytes" in declared and not has_manifest:
        raise ValueError("point record bytes need a frozen point manifest")
    return axes, requests, declared, context, expected_sources, manifest_pin, expected_attempts


def _read_responses(payload):
    _object(payload, {"responses"}, "response payload")
    out = {}
    for response in _sequence(payload["responses"], "response"):
        _object(response, {"call_id","axis_id","first_returned_index","returned_rows","status"}, "response")
        call,axis = _id(response["call_id"]),_id(response["axis_id"])
        if call in out:
            raise ValueError("duplicate response")
        count = _int(response["returned_rows"],0,MAX_BOUND)
        begin = response["first_returned_index"]
        status = response["status"]
        if status == "FAILED":
            if count or begin is not None:
                raise ValueError("failed response cannot carry returned rows")
        elif status == "RETRIEVED":
            if not count:
                raise ValueError("retrieved response cannot be empty")
            _int(begin,0,MAX_BOUND-count)
        else:
            raise ValueError("unknown response status")
        out[call]=(axis,begin,count,status)
    return out


def _uncovered(required, seen):
    merged = []
    for a,b in sorted(seen):
        if not merged or a > merged[-1][1]:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    gaps, j = [], 0
    for a,b in required:
        while j < len(merged) and merged[j][1] <= a:
            j += 1
        while j < len(merged) and merged[j][0] < b:
            c,d = merged[j]
            if c > a:
                gaps.append([a,c])
            a = max(a,d)
            if d >= b:
                break
            j += 1
        if a < b:
            gaps.append([a,b])
    return gaps


def _read_point_manifest(raw, digest, context, axes, expected_sources):
    payload = _pinned(raw, digest)
    _object(payload, {"acquisition_context_sha256", "rows"}, "point manifest")
    if payload["acquisition_context_sha256"] != context:
        raise ValueError("point manifest acquisition context mismatch")
    records = {}
    for row in _sequence(payload["rows"], "point manifest"):
        _object(row, {"axis_id", "native_index", "axis_source_sha256",
                      "record_sha256"}, "manifest point")
        axis = _id(row["axis_id"])
        if axis not in axes or row["axis_source_sha256"] != expected_sources[axis]:
            raise ValueError("point manifest axis source mismatch")
        index = _int(row["native_index"], 0, axes[axis][0] - 1)
        key = axis, index
        if key in records:
            raise ValueError("duplicate manifest point")
        records[key] = _source_digest(row["record_sha256"])
    return records


def _record_bytes_digest(value):
    """Hash only canonical, nonempty standard base64 within a fixed budget."""
    if type(value) is not str or not 0 < len(value) <= 4 * ((MAX_RECORD_BYTES + 2) // 3):
        return None
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        return None
    if not 0 < len(raw) <= MAX_RECORD_BYTES or base64.b64encode(raw).decode("ascii") != value:
        return None
    return hashlib.sha256(raw).hexdigest()


def _read_points(payload, needs_ordinals, manifest=None, needs_record_bytes=False):
    _object(payload, {"rows"}, "point ledger")
    out, ordinals = defaultdict(Counter), defaultdict(list)
    record_mismatches = set()
    for row in _sequence(payload["rows"], "returned point"):
        fields = {"call_id","axis_id","native_index"}
        if needs_ordinals:
            fields.add("call_row_ordinal")
        if manifest is not None and "record_sha256" in row:
            fields.add("record_sha256")
        if needs_record_bytes and "record_bytes_b64" in row:
            fields.add("record_bytes_b64")
        _object(row, fields, "returned point")
        call,axis = _id(row["call_id"]),_id(row["axis_id"])
        index = _int(row["native_index"],0,MAX_BOUND-1)
        out[call][(axis,index)] += 1
        if manifest is not None:
            seen = _source_digest(row["record_sha256"]) if "record_sha256" in row else None
            frozen = manifest.get((axis, index))
            if needs_record_bytes:
                computed = _record_bytes_digest(row.get("record_bytes_b64"))
                matches = computed is not None and computed == frozen and (seen is None or seen == computed)
            else:
                matches = frozen is not None and seen == frozen
            if not matches:
                record_mismatches.add((call, axis, index))
        if needs_ordinals:
            ordinal = _int(row["call_row_ordinal"],0,MAX_BOUND-1)
            ordinals[call].append((ordinal,axis,index))
    return out, ordinals, [list(row) for row in sorted(record_mismatches)]


def _ordinal_mismatches(ordinals, observed):
    mismatches = []
    for call in sorted(ordinals.keys() & observed.keys()):
        declared_axis,first,n,status = observed[call]
        if status != "RETRIEVED":
            continue  # existing point ledger diagnoses rows on failed calls
        for ordinal,axis,index in sorted(ordinals[call]):
            if axis == declared_axis and (ordinal >= n or index != first + ordinal):
                mismatches.append([call,axis,ordinal,index])
    return mismatches


def _plan_point_mismatches(points, ordinals, requests):
    """Check independently known plan roles without using projected responses."""
    mismatches, misplaced = [], []
    for call in sorted(points.keys() & requests.keys()):
        planned_axis, first, _, count = requests[call]
        for axis, index in sorted(points[call]):
            if axis != planned_axis:
                mismatches.append([call, axis, index, "WRONG_FROZEN_AXIS"])
            elif not first <= index < first + count:
                mismatches.append([call, axis, index, "OUTSIDE_FROZEN_SPAN"])
        for ordinal, axis, index in sorted(set(ordinals.get(call, ()))):
            if (axis == planned_axis and first <= index < first + count and
                    (ordinal >= count or index != first + ordinal)):
                misplaced.append([call, axis, ordinal, index])
    return mismatches, misplaced


def _reconcile_points(points, observed):
    missing = {}
    unexpected = sorted(points.keys() - observed.keys())
    duplicate, wrong_axis, outside = [], [], []
    for call, indexed in sorted(points.items()):
        for (axis,index),count in sorted(indexed.items()):
            if count > 1:
                duplicate.append([call,axis,index,count])
            if call not in observed:
                continue
            declared_axis,first,n,status = observed[call]
            if axis != declared_axis:
                wrong_axis.append([call,axis,index])
            elif status != "RETRIEVED" or not first <= index < first+n:
                outside.append([call,axis,index])
    for call,(axis,first,n,status) in sorted(observed.items()):
        if status != "RETRIEVED":
            continue
        intervals = ((idx,idx+1) for named,idx in points.get(call,{})
                     if named == axis and first <= idx < first+n)
        gaps = _uncovered([(first,first+n)],intervals)
        if gaps:
            missing[call] = gaps
    return {"missing_point_ranges_by_call":missing,"unexpected_point_calls":unexpected,
            "duplicate_points_within_call":duplicate,"point_axis_mismatches":wrong_axis,
            "points_outside_retrieved_span":outside}


def _read_native_status(payload, needs_invoked_request=False, needs_return_count=False):
    _object(payload, {"results"}, "native status ledger")
    out = {}
    for row in _sequence(payload["results"], "native result"):
        has_invocation = needs_invoked_request and type(row) is dict and "invoked_request" in row
        has_count = needs_return_count and type(row) is dict and "native_returned_rows" in row
        _object(row, {"call_id", "axis_id", "outcome"} |
                ({"invoked_request"} if has_invocation else set()) |
                ({"native_returned_rows"} if has_count else set()), "native result")
        return_count = _int(row["native_returned_rows"], 0, MAX_BOUND) if has_count else None
        invocation = None
        if has_invocation:
            args = row["invoked_request"]
            _object(args, {"first_index", "requested_rows"}, "invoked request")
            invocation = [_int(args["first_index"], 0, MAX_BOUND-1),
                          _int(args["requested_rows"], 1, MAX_BOUND)]
        call, axis = _id(row["call_id"]), _id(row["axis_id"])
        outcome = row["outcome"]
        if call in out:
            raise ValueError("duplicate native call status")
        if type(outcome) is not str or outcome not in ("OK","RANGE_CLIPPED","ERROR","OTHER_WARNING"):
            raise ValueError("unknown native call status classification")
        out[call] = axis, outcome, invocation, return_count
    return out


def _read_axis_availability(payload):
    _object(payload, {"axes"}, "axis availability ledger")
    out = {}
    for row in _sequence(payload["axes"], "observed axis availability"):
        _object(row, {"axis_id", "available_length"}, "observed axis availability")
        axis = _id(row["axis_id"])
        if axis in out:
            raise ValueError("duplicate observed axis availability")
        out[axis] = _int(row["available_length"], 0, MAX_BOUND)
    return out


_ATTEMPT_ROSTERS = {"responses":"responses", "native_status":"results", "point":"rows",
                    "projection_count_bounds":"bounds"}


def _source_digest(value):
    if type(value) is not str or not DIGEST.fullmatch(value):
        raise ValueError("invalid axis source SHA-256")
    return value


def _extract_evidence_identities(payload, role, tokens, expected, requests, source_mismatches):
    is_availability = role == "axis_availability"
    field = "axes" if is_availability else _ATTEMPT_ROSTERS[role]
    _object(payload, {field}, role + " payload")
    rows = []
    for row in _sequence(payload[field], role):
        if type(row) is not dict:
            raise ValueError(f"invalid {role} row")
        row = dict(row)
        if is_availability:
            key = axis = _id(row.get("axis_id"))
        else:
            key = _id(row.get("call_id"))
            planned = requests.get(key)
            axis = planned[0] if planned is not None else None
            token = _id(row.pop("attempt_id")) if "attempt_id" in row else None
            tokens[key][role].add(token)
        if expected:
            source = (_source_digest(row.pop("axis_source_sha256"))
                      if "axis_source_sha256" in row else None)
            frozen = expected.get(axis)
            if frozen is not None and source != frozen:
                source_mismatches[role][key].add(source)
        rows.append(row)
    return {field:rows}


def _reconcile_attempts(tokens):
    by_token, conflicts, missing, quarantined = defaultdict(set), [], [], set()
    for call, roles in sorted(tokens.items()):
        values = set()
        for role, members in sorted(roles.items()):
            if None in members:
                missing.append([call, role])
                quarantined.add(call)
            for token in members - {None}:
                by_token[token].add(call)
                values.add(token)
        if len(values) > 1:
            conflicts.append([call, sorted(values)])
            quarantined.add(call)
    reused = []
    for token, calls in sorted(by_token.items()):
        if len(calls) > 1:
            reused.append([token, sorted(calls)])
            quarantined.update(calls)
    return {"missing_attempt_identity":missing, "conflicting_attempt_identities":conflicts,
            "reused_attempt_identities":reused}, quarantined


def _read_projection_count_bounds(payload):
    _object(payload, {"bounds"}, "projection count bounds payload")
    bounds = {}
    minimum, maximum = "min_returned_rows", "max_returned_rows"
    for row in _sequence(payload["bounds"], "projection count bounds"):
        sides = {minimum, maximum} & row.keys()
        _object(row, {"call_id", "axis_id"} | sides, "projection count bound")
        if not sides:
            raise ValueError("projection count bracket needs at least one bound")
        call, axis = _id(row["call_id"]), _id(row["axis_id"])
        if call in bounds:
            raise ValueError("duplicate projection count bracket call")
        lower = _int(row[minimum], 0, MAX_BOUND) if minimum in sides else None
        upper = _int(row[maximum], 0, MAX_BOUND) if maximum in sides else None
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("reversed projection count bracket")
        bounds[call] = (axis, lower, upper)
    return bounds


def audit(plan, plan_sha256, receipts, receipts_sha256, *,
          point_ledger=None, point_ledger_sha256=None,
          native_status_ledger=None, native_status_ledger_sha256=None,
          axis_availability_ledger=None, axis_availability_ledger_sha256=None,
          point_manifest=None, projection_count_ledger=None,
          projection_count_ledger_sha256=None):
    (axes, requests, declared, context, expected_sources,
     manifest_pin, expected_attempts) = _read_plan(_pinned(plan,plan_sha256))
    if point_manifest is not None and manifest_pin is None:
        raise ValueError("point manifest requires a frozen plan manifest pin")
    manifest = None
    if manifest_pin is not None:
        manifest = ({} if point_manifest is None else
                    _read_point_manifest(point_manifest, manifest_pin, context,
                                         axes, expected_sources))
    needs_availability = "require_axis_availability" in declared
    needs_call_evidence = "require_call_evidence" in declared
    binding_mismatches = {}
    attempt_tokens = defaultdict(lambda: defaultdict(set))
    needs_attempt = "require_attempt_identity" in declared
    source_mismatches = defaultdict(lambda: defaultdict(set))

    def evidence(raw, digest, role, *, bindings=binding_mismatches,
                 tokens=attempt_tokens, sources=source_mismatches):
        payload = _pinned(raw, digest)
        if context is None or type(payload) is not dict:
            return payload
        expected = {"acquisition_context_sha256":context, "frozen_plan_sha256":plan_sha256}
        payload = dict(payload)
        mismatches = []
        for key, value in expected.items():
            if key not in payload:
                mismatches.append("missing_" + key)
                continue
            actual = payload.pop(key)
            if type(actual) is not str or not DIGEST.fullmatch(actual):
                raise ValueError(f"invalid {role} {key}")
            if actual != value:
                mismatches.append(key)
        if mismatches:
            bindings[role] = mismatches
        if ((needs_attempt and role in _ATTEMPT_ROSTERS) or
                (expected_sources and role == "axis_availability")):
            return _extract_evidence_identities(payload, role, tokens, expected_sources,
                                                requests, sources)
        return payload

    observed = _read_responses(evidence(receipts,receipts_sha256,"responses"))
    missing = sorted(requests.keys() - observed.keys())
    unexpected = sorted(observed.keys() - requests.keys())
    failed, mismatched, clipped = [], [], []
    ledger = None
    status_mismatches = []
    invocation_mismatches = []
    return_count_mismatches = []
    return_count_lower_bound_conflicts = []
    return_count_upper_bound_conflicts = []
    return_count_invocation_ceiling_conflicts = []
    return_count_ordinal_extent_conflicts = []
    needs_invoked_request = "require_invoked_request" in declared
    needs_return_count = "require_native_return_count" in declared
    if native_status_ledger is not None or native_status_ledger_sha256 is not None:
        ledger = _read_native_status(evidence(native_status_ledger,native_status_ledger_sha256,"native_status"),
                                     needs_invoked_request, needs_return_count)
    details = {}
    has_brackets = (projection_count_ledger is not None or
                    projection_count_ledger_sha256 is not None)
    brackets, qualified_brackets, bracket_conflicts = {}, set(), []
    if has_brackets:
        if not expected_attempts or not needs_return_count:
            raise ValueError("projection count brackets require frozen attempt IDs and native counts")
        role = "projection_count_bounds"
        bound_tokens = defaultdict(lambda: defaultdict(set))
        bound_sources = defaultdict(lambda: defaultdict(set))
        bound_bindings = {}
        brackets = _read_projection_count_bounds(
            evidence(projection_count_ledger, projection_count_ledger_sha256, role,
                     bindings=bound_bindings, tokens=bound_tokens, sources=bound_sources))
        token_uses = Counter(token for roles in bound_tokens.values() for token in roles[role])
        unqualified = []
        for call in sorted(brackets.keys() & requests.keys()):
            reasons = []
            if brackets[call][0] != requests[call][0]:
                reasons.append("axis")
            token = expected_attempts[call]
            if bound_tokens[call][role] != {token} or token_uses[token] != 1:
                reasons.append("attempt")
            if call in bound_sources.get(role, {}):
                reasons.append("source")
            if reasons:
                unqualified.append([call, reasons])
            elif not bound_bindings:
                qualified_brackets.add(call)
        details.update(projection_count_binding_mismatches=bound_bindings.get(role, []),
                       unexpected_projection_count_calls=sorted(brackets.keys()-requests.keys()),
                       unqualified_projection_count_brackets=unqualified,
                       projection_count_bracket_conflicts=bracket_conflicts)
    if manifest_pin is not None:
        details["missing_required_point_manifest"] = point_manifest is None
    admissible_axes = set(axes)
    if axis_availability_ledger is not None or axis_availability_ledger_sha256 is not None:
        if not needs_availability:
            raise ValueError("axis availability ledger requires a frozen plan availability gate")
        availability = _read_axis_availability(
            evidence(axis_availability_ledger, axis_availability_ledger_sha256,"axis_availability"))
    else:
        availability = {}
    if needs_availability:
        common = sorted(axes.keys() & availability.keys())
        differences = [[axis, axes[axis][0], availability[axis]]
                       for axis in common if axes[axis][0] != availability[axis]]
        admissible_axes = {axis for axis in common if axes[axis][0] == availability[axis]}
        details.update(missing_axis_availability=sorted(axes.keys() - availability.keys()),
                       unexpected_axis_availability=sorted(availability.keys() - axes.keys()),
                       axis_availability_mismatches=differences)
    needs_record_bytes = "require_point_record_bytes" in declared
    has_points = point_ledger is not None or point_ledger_sha256 is not None
    inconsistent_points = set()
    inconsistent_capture = set()
    if has_points:
        needs_ordinals = "require_point_ordinals" in declared
        points, ordinals, record_mismatches = _read_points(
            evidence(point_ledger,point_ledger_sha256,"point"), needs_ordinals, manifest,
            needs_record_bytes=needs_record_bytes)
        if manifest_pin is not None:
            details["point_record_mismatches"] = record_mismatches
            inconsistent_capture.update(row[0] for row in record_mismatches)
        if needs_ordinals:
            ordinal_mismatches = _ordinal_mismatches(ordinals, observed)
            details["point_ordinal_mismatches"] = ordinal_mismatches
            inconsistent_points.update(row[0] for row in ordinal_mismatches)
        plan_points, plan_ordinals = _plan_point_mismatches(points, ordinals, requests)
        details["point_plan_mismatches"] = plan_points
        inconsistent_capture.update(row[0] for row in plan_points)
        if needs_ordinals:
            details["point_plan_ordinal_mismatches"] = plan_ordinals
            inconsistent_capture.update(row[0] for row in plan_ordinals)
        details.update(_reconcile_points(points, observed))
        inconsistent_capture.update(row[0] for row in details["duplicate_points_within_call"])
        inconsistent_points.update(inconsistent_capture)
        inconsistent_points.update(details["missing_point_ranges_by_call"])
        for key in ("point_axis_mismatches",
                    "points_outside_retrieved_span"):
            inconsistent_points.update(row[0] for row in details[key])
    missing_ledgers = []
    if needs_call_evidence:
        if not has_points:
            missing_ledgers.append("point")
        if ledger is None:
            missing_ledgers.append("native_status")
        details["missing_required_call_ledgers"] = missing_ledgers
    if context is not None:
        details["evidence_context_mismatches"] = binding_mismatches
    if needs_attempt:
        attempt_details, inconsistent_attempts = _reconcile_attempts(attempt_tokens)
        details.update(attempt_details)
        if expected_attempts:
            frozen_mismatches = []
            for call in sorted(expected_attempts.keys() & attempt_tokens.keys()):
                expected_attempt = expected_attempts[call]
                for role, tokens in sorted(attempt_tokens[call].items()):
                    wrong = sorted(tokens - {None, expected_attempt})
                    if wrong:
                        frozen_mismatches.append([call, role, expected_attempt, wrong])
                        inconsistent_attempts.add(call)
            details["frozen_attempt_identity_mismatches"] = frozen_mismatches
    else:
        inconsistent_attempts = set()
    inconsistent_sources = set()
    if expected_sources:
        admissible_axes.difference_update(source_mismatches.get("axis_availability", {}))
        mismatched_sources = []
        for role, members in sorted(source_mismatches.items()):
            for key, sources in sorted(members.items()):
                axis = key if role == "axis_availability" else requests[key][0]
                if role != "axis_availability":
                    inconsistent_sources.add(key)
                mismatched_sources.append([role, key, expected_sources[axis],
                                           sorted(sources, key=lambda x: x or "")])
        details["axis_source_binding_mismatches"] = mismatched_sources
    native_tokens = {
        call: roles["native_status"] for call, roles in attempt_tokens.items()
        if "native_status" in roles
    } if expected_attempts and needs_return_count else {}
    native_token_use = Counter(token for tokens in native_tokens.values() for token in tokens)
    independent_tokens = {role: {
        call: roles[role] for call, roles in attempt_tokens.items() if role in roles
    } for role in ("responses", "point")} if expected_attempts and needs_return_count else {}
    independent_use = {role: Counter(token for tokens in calls.values() for token in tokens)
                       for role, calls in independent_tokens.items()}

    def frozen_attempt_qualified(call, role):
        token = expected_attempts[call]
        return (role not in binding_mismatches
                and call not in source_mismatches.get(role, {})
                and independent_tokens[role].get(call) == {token}
                and independent_use[role][token] == 1)
    incompatible_native = set()
    if has_brackets:
        capture_conflicts, invocation_bracket_conflicts, clipped_bracket_conflicts = [], [], []
        details["projection_upper_vs_captured_extent_conflicts"] = capture_conflicts
        details["projection_lower_vs_invocation_ceiling_conflicts"] = invocation_bracket_conflicts
        details["projection_lower_vs_observed_clipped_ceiling_conflicts"] = clipped_bracket_conflicts
        if has_points and not details.get("missing_required_point_manifest"):
            for call in sorted(qualified_brackets):
                _, _, upper = brackets[call]
                if (upper is None or call in inconsistent_capture or
                        not frozen_attempt_qualified(call, "point")):
                    continue
                captured = len(points.get(call, {}))
                extent = (1 + max((i for i, _, _ in ordinals.get(call, ())), default=-1)
                          if "require_point_ordinals" in declared else captured)
                if upper < max(captured, extent):
                    capture_conflicts.append([call, upper, captured, extent])
                    incompatible_native.add(call)
    if ledger is not None:
        for call in sorted(requests.keys() & ledger.keys()):
            axis, begin, requested, expected = requests[call]
            native_axis, native_outcome, invocation, native_count = ledger[call]
            response = observed.get(call)
            expected_outcome = None
            if response is not None:
                expected_outcome = ("ERROR" if response[3] == "FAILED" else
                                    "RANGE_CLIPPED" if expected < requested else "OK")
            if (native_axis != axis or
                    (expected_outcome is not None and native_outcome != expected_outcome)):
                status_mismatches.append([call, axis, expected_outcome, native_axis, native_outcome])
                incompatible_native.add(call)
            if needs_invoked_request and invocation != [begin, requested]:
                invocation_mismatches.append([call, [begin, requested], invocation])
                incompatible_native.add(call)
            # Projection agreement neither proves nor refutes this independent
            # ceiling. In particular, both reports can share an oversized
            # value. The native row still needs the frozen axis and invocation.
            native_shape_qualified = (
                needs_return_count and native_count is not None
                and native_axis == axis
                and invocation == [begin, requested]
                and native_outcome in ("OK", "RANGE_CLIPPED"))
            native_bound_qualified = (
                native_shape_qualified and axis in admissible_axes
                and not (binding_mismatches.keys() - {"point"})
                and call not in inconsistent_attempts and call not in inconsistent_sources)
            if expected_attempts:
                expected_token = expected_attempts[call]
                native_invocation_qualified = (
                    native_axis == axis and invocation == [begin, requested]
                    and "native_status" not in binding_mismatches
                    and call not in source_mismatches.get("native_status", {})
                    and native_tokens.get(call) == {expected_token}
                    and native_token_use[expected_token] == 1)
                native_identity_qualified = native_shape_qualified and native_invocation_qualified
                availability_qualified = (axis in admissible_axes
                                          and "axis_availability" not in binding_mismatches)
                if native_invocation_qualified and call in qualified_brackets:
                    _, lower, upper = brackets[call]
                    if lower is not None and lower > invocation[1]:
                        invocation_bracket_conflicts.append([call, lower, invocation[1]])
                        incompatible_native.add(call)
                    if needs_availability and availability_qualified and lower is not None:
                        capacity = min(invocation[1], max(0, availability[axis] - invocation[0]))
                        if capacity < invocation[1] and lower > capacity:
                            clipped_bracket_conflicts.append([call, lower, capacity])
                            incompatible_native.add(call)
                    if native_identity_qualified and (
                            (lower is not None and native_count < lower) or
                            (upper is not None and native_count > upper)):
                        bracket_conflicts.append([call, lower, upper, native_count])
                        incompatible_native.add(call)
                native_ceiling_qualified = native_identity_qualified and availability_qualified
                if (needs_availability and not availability_qualified
                        and native_identity_qualified and native_count > requested):
                    return_count_invocation_ceiling_conflicts.append([call, requested, native_count])
            else:
                native_ceiling_qualified = native_bound_qualified
            if native_ceiling_qualified and native_count > expected:
                return_count_upper_bound_conflicts.append([call, expected, native_count])
            # A separately frozen attempt can pair independently clean
            # capture with native evidence even when the projected ledger
            # refers to another attempt, an unqualified source/context, or
            # violates the frozen retrieval axis or returned span.
            # Never use projection-derived point gaps to reject that capture
            # and never use this fallback in place of a qualified projection.
            if expected_attempts:
                projection_usable = (
                    response is not None and frozen_attempt_qualified(call, "responses")
                    and response[0] == axis
                    and (response[3] != "RETRIEVED" or response[1:3] == (begin, expected)))
                lower_qualified = (
                    native_identity_qualified and has_points and not projection_usable
                    and frozen_attempt_qualified(call, "point")
                    and call not in inconsistent_capture)
            else:
                expected_success = "RANGE_CLIPPED" if expected < requested else "OK"
                lower_qualified = (
                    native_bound_qualified and response is None
                    and call not in incompatible_native and has_points
                    and "point" not in binding_mismatches
                    and call not in inconsistent_points and native_outcome == expected_success)
            # Only independently bound same-invocation successful records
            # can be compared as equality evidence in strict identity mode.
            # Unqualified records still hold delivery via their own diagnostics.
            if (needs_return_count and response is not None and response[3] == "RETRIEVED"
                    and native_count != response[2]
                    and (not expected_attempts or (native_identity_qualified and projection_usable))):
                return_count_mismatches.append([call, response[2], native_count])
                incompatible_native.add(call)
            if lower_qualified:
                captured_lower_bound = len(points.get(call, {}))
                if native_count < captured_lower_bound:
                    return_count_lower_bound_conflicts.append([call, captured_lower_bound, native_count])
                elif "require_point_ordinals" in declared:
                    captured_extent = 1 + max(
                        (ordinal for ordinal, _, _ in ordinals.get(call, ())), default=-1)
                    if native_count < captured_extent:
                        return_count_ordinal_extent_conflicts.append(
                            [call, captured_extent, native_count])
    delivered = defaultdict(list)
    for call in sorted(requests.keys() & observed.keys()):
        axis,begin,requested,expected = requests[call]
        actual_axis,actual_begin,actual,status = observed[call]
        compatible_status = ledger is None or (call in ledger and call not in incompatible_native)
        if axis != actual_axis or (status == "RETRIEVED" and
                (begin != actual_begin or expected != actual)):
            mismatched.append([call,axis,begin,expected,actual_axis,actual_begin,actual])
        elif status == "FAILED":
            failed.append(call)
        elif (not missing_ledgers and not binding_mismatches and
              not details.get("missing_required_point_manifest") and axis in admissible_axes and
              compatible_status and call not in inconsistent_points and
              call not in inconsistent_attempts and call not in inconsistent_sources):
            if expected < requested:
                clipped.append([call,requested,actual])
            delivered[axis].append((begin,begin+actual))
    gaps={}
    for axis,(_,required) in sorted(axes.items()):
        missing_intervals = _uncovered(required,delivered[axis])
        if missing_intervals:
            gaps[axis]=missing_intervals
    scope = "PINNED_WGFMU_DECLARED_RETRIEVAL_RESPONSE_SPANS_ONLY"
    if has_points:
        scope = "PINNED_WGFMU_RETRIEVAL_AND_DECLARED_POINT_LABELS_ONLY"
    if ledger is not None:
        details.update(missing_native_status_calls=sorted(requests.keys()-ledger.keys()),
                       unexpected_native_status_calls=sorted(ledger.keys()-requests.keys()),
                       native_status_mismatches=status_mismatches)
        scope = ("PINNED_WGFMU_RETRIEVAL_STATUS_AND_POINT_LABELS_ONLY"
                 if has_points else "PINNED_WGFMU_RETRIEVAL_AND_DECLARED_STATUS_ONLY")
    if needs_call_evidence:
        scope = scope.removesuffix("_ONLY") + "_UNDER_FROZEN_CALL_EVIDENCE_POLICY_ONLY"
    if "require_point_ordinals" in declared:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_CALL_ROW_ORDINALS_ONLY"
    if needs_availability:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_AXIS_AVAILABILITY_ONLY"
    if context is not None:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_ACQUISITION_AND_PLAN_BINDING_ONLY"
    if needs_attempt:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_ATTEMPT_IDENTITY_ONLY"
    if expected_attempts:
        scope = scope.removesuffix("_ONLY") + "_WITH_FROZEN_ATTEMPT_IDS_ONLY"
    if needs_invoked_request:
        details["native_invoked_request_mismatches"] = invocation_mismatches
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_INVOCATION_ARGUMENTS_ONLY"
    if needs_return_count:
        details["native_return_count_mismatches"] = return_count_mismatches
        details["native_return_count_lower_bound_conflicts"] = return_count_lower_bound_conflicts
        details["native_return_count_upper_bound_conflicts"] = return_count_upper_bound_conflicts
        if "require_point_ordinals" in declared:
            details["native_return_count_ordinal_extent_conflicts"] = return_count_ordinal_extent_conflicts
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_NATIVE_RETURN_COUNT_ONLY"
    if needs_return_count and expected_attempts and needs_availability:
        details["native_return_count_invocation_ceiling_conflicts"] = (
            return_count_invocation_ceiling_conflicts)
    if has_brackets:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_PROJECTION_COUNT_BRACKETS_ONLY"
    if expected_sources:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_AXIS_SOURCE_BINDING_ONLY"
    if needs_record_bytes:
        scope = scope.removesuffix("_ONLY") + "_WITH_VERIFIED_SUPPLIED_POINT_RECORD_BYTES_ONLY"
    elif manifest_pin is not None:
        scope = scope.removesuffix("_ONLY") + "_WITH_DECLARED_POINT_RECORD_BINDING_ONLY"
    return {"status":"HOLD" if any((missing,unexpected,failed,mismatched,gaps,*details.values())) else "PASS",
            "scope":scope,
            "missing_responses":missing,"unexpected_responses":unexpected,
            "failed_responses":failed,"response_mismatches":mismatched,
            "verified_clipping":clipped,"uncovered_required_ranges":gaps,**details}


def _read(path):
    with path.open("rb") as f:
        return f.read(MAX_BYTES+1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("receipts",type=Path)
    p.add_argument("--expected-plan-sha256",required=True)
    p.add_argument("--expected-receipts-sha256",required=True)
    p.add_argument("--point-ledger",type=Path,
                   help="separately preserved returned indices (not regenerated from requests)")
    p.add_argument("--expected-point-ledger-sha256")
    p.add_argument("--native-status-ledger",type=Path,
                   help="separately preserved and classified native return statuses")
    p.add_argument("--expected-native-status-ledger-sha256")
    p.add_argument("--projection-count-ledger", type=Path,
                   help="optional separately preserved inclusive count brackets")
    p.add_argument("--expected-projection-count-ledger-sha256")
    p.add_argument("--axis-availability-ledger", type=Path,
                   help="separately preserved observed per-axis index-space lengths")
    p.add_argument("--expected-axis-availability-ledger-sha256")
    p.add_argument("--point-manifest", type=Path,
                   help="independent point-record snapshot pinned by the frozen plan")
    args = p.parse_args(argv)
    try:
        out = audit(_read(args.plan),args.expected_plan_sha256,
                    _read(args.receipts),args.expected_receipts_sha256,
                    point_ledger=_read(args.point_ledger) if args.point_ledger else None,
                    point_ledger_sha256=args.expected_point_ledger_sha256,
                    native_status_ledger=_read(args.native_status_ledger) if args.native_status_ledger else None,
                    native_status_ledger_sha256=args.expected_native_status_ledger_sha256,
                    axis_availability_ledger=_read(args.axis_availability_ledger)
                    if args.axis_availability_ledger else None,
                    axis_availability_ledger_sha256=args.expected_axis_availability_ledger_sha256,
                    point_manifest=_read(args.point_manifest) if args.point_manifest else None,
                    projection_count_ledger=_read(args.projection_count_ledger)
                    if args.projection_count_ledger else None,
                    projection_count_ledger_sha256=args.expected_projection_count_ledger_sha256)
    except (OSError,ValueError,RecursionError) as exc:
        print(json.dumps({"status":"INVALID","reason":str(exc)},sort_keys=True))
        return 2
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
