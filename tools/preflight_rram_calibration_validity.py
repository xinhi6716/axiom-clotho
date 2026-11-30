"""Check whether planned reads have in-scope, time-valid calibration metadata."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import re


UTC_BASE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
UTC_SECOND = re.compile(UTC_BASE + r"Z")
UTC_NANOSECOND = re.compile(rf"({UTC_BASE})(?:[.]([0-9]{{1,9}}))?Z")


def instant(value, *, subsecond=False):
    if not subsecond:
        if not UTC_SECOND.fullmatch(value):
            raise ValueError
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ"), 0
    match = UTC_NANOSECOND.fullmatch(value)
    if match is None:
        raise ValueError
    seconds, fraction = match.groups()
    # Parse the calendar independently; datetime's fractional precision is
    # microseconds. Comparing (calendar second, integer ns) preserves the
    # half-open endpoints exactly without any float or epoch conversion.
    nanos = int((fraction or "").ljust(9, "0"))
    return datetime.strptime(seconds, "%Y-%m-%dT%H:%M:%S"), nanos


def rows(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError
        for row in reader:
            if None in row or any(not value or value != value.strip() for value in row.values()):
                raise ValueError
            yield row


def known_scope(row):
    scope = tuple(row[field] for field in ("instrument", "channel", "measurand"))
    if any(value.casefold() == "unknown" for value in scope):
        raise ValueError
    return scope


def closed_receipts(path, key_field, time_prefix, expected, *, subsecond):
    time_fields = [f"{time_prefix}_earliest_utc", f"{time_prefix}_latest_utc"]
    received = {}
    for row in rows(path, [key_field, *time_fields]):
        key = row[key_field]
        lo, hi = (instant(row[name], subsecond=subsecond) for name in time_fields)
        if key not in expected or key in received or lo > hi:
            raise ValueError
        received[key] = lo, hi
    return received


def certificate_asof(available, decision):
    """Strict availability before a decision for every feasible pair of instants."""
    if available[1] < decision[0]:
        return "available_before_decision"
    if available[0] >= decision[1]:
        return "not_available_before_decision"
    return "ambiguous_availability"


def read_receipt_order(capture, receipt, decision):
    """Check that a read can be captured, received and then evaluated."""
    # One and the same receipt must permit both inequalities. Independently
    # feasible adjacent relations can rely on different receipt times.
    first_possible_receipt = max(capture[0], receipt[0])
    if first_possible_receipt > receipt[1] or first_possible_receipt >= decision[1]:
        return "impossible_read_receipt_order"
    if capture[1] <= receipt[0] and receipt[1] < decision[0]:
        return "received_before_decision_after_capture"
    return "ambiguous_read_receipt_order"


def capture_validity(earliest, latest, start, end, withdrawal=None):
    if latest < start:
        return "before_validity"
    if earliest >= end:
        return "expired"
    if withdrawal is not None and withdrawal < end:
        if withdrawal <= start or earliest >= withdrawal:
            return "withdrawn"
        if withdrawal <= latest:
            return "straddles_withdrawal"
    if earliest < start or latest >= end:
        return "straddles_validity"
    return "valid"


def withdrawal_asof(retrospective, absent, notice, decision):
    """Return notice status and the possible capture status(es) at decision."""
    if retrospective == absent:
        return "no_effect_on_read", (absent,)
    if decision is None:
        return "missing_decision_receipt", (absent, retrospective)
    if notice is None:
        return "missing_withdrawal_receipt", (absent, retrospective)
    order = certificate_asof(notice, decision)
    if order == "available_before_decision":
        return "known_before_decision", (retrospective,)
    if order == "not_available_before_decision":
        return "not_known_before_decision", (absent,)
    return "ambiguous_notice", (absent, retrospective)


def audit(roster_path, evidence_path, cert_path, *, require_range=False, capture_bounds=False,
          withdrawals_path=None, require_planned_range=False, subsecond_utc=False,
          certificate_receipts_path=None, decision_receipts_path=None,
          withdrawal_receipts_path=None, read_receipts_path=None):
    if (certificate_receipts_path is None) != (decision_receipts_path is None):
        raise ValueError
    asof_gate = certificate_receipts_path is not None
    withdrawal_asof_gate = withdrawal_receipts_path is not None
    read_order_gate = read_receipts_path is not None
    if read_order_gate and not asof_gate:
        raise ValueError
    if withdrawal_asof_gate and (withdrawals_path is None or not asof_gate):
        raise ValueError
    require_range = require_range or require_planned_range
    range_field = ["range"] if require_range else []
    roster = {}
    roster_range_field = ["expected_range"] if require_planned_range else []
    for row in rows(roster_path, ["read_id", "instrument", "channel", "measurand"] + roster_range_field):
        key = row.pop("read_id")
        if key in roster:
            raise ValueError
        expected_range = row.get("expected_range")
        if expected_range is not None and expected_range.casefold() == "unknown":
            raise ValueError
        roster[key] = known_scope(row), expected_range
    if not roster:
        raise ValueError

    certificates = {}
    known_scopes = set()
    for row in rows(cert_path, ["certificate", "instrument", "channel", "measurand", "from_utc", "until_utc"] + range_field):
        start = instant(row["from_utc"], subsecond=subsecond_utc)
        end = instant(row["until_utc"], subsecond=subsecond_utc)
        scope = known_scope(row)
        if row["certificate"].casefold() == "unknown":
            raise ValueError
        key = (row["certificate"], scope)
        known_scopes.add(key)
        if require_range:
            if row["range"].casefold() == "unknown":
                raise ValueError
            key += (row["range"],)
        if key in certificates or start >= end:
            raise ValueError
        certificates[key] = start, end
    known_ids = {cert for cert, _ in known_scopes}

    if asof_gate:
        certificate_receipts = closed_receipts(
            certificate_receipts_path, "certificate", "available", known_ids, subsecond=subsecond_utc)
        decision_receipts = closed_receipts(
            decision_receipts_path, "read_id", "decision", roster, subsecond=subsecond_utc)
    if read_order_gate:
        read_receipts = closed_receipts(
            read_receipts_path, "read_id", "received", roster, subsecond=subsecond_utc)

    withdrawals = {}
    if withdrawals_path is not None:
        for row in rows(withdrawals_path, ["certificate", "withdrawn_from_utc"]):
            cert = row["certificate"]
            if cert not in known_ids or cert in withdrawals:
                raise ValueError
            withdrawals[cert] = instant(row["withdrawn_from_utc"], subsecond=subsecond_utc)

    if withdrawal_asof_gate:
        withdrawal_receipts = closed_receipts(
            withdrawal_receipts_path, "certificate", "notice", withdrawals, subsecond=subsecond_utc)

    evidence = {}
    time_fields = ["capture_earliest_utc", "capture_latest_utc"] if capture_bounds else ["capture_utc"]
    for row in rows(evidence_path, ["read_id", *time_fields, "certificate"] + range_field):
        key = row["read_id"]
        if key not in roster or key in evidence:
            raise ValueError
        earliest = instant(row[time_fields[0]], subsecond=subsecond_utc)
        latest = instant(row[time_fields[-1]], subsecond=subsecond_utc)
        if earliest > latest:
            raise ValueError
        evidence[key] = earliest, latest, row["certificate"], row.get("range")

    reasons = dict.fromkeys(("valid", "missing_read_metadata", "unknown_certificate",
                             "scope_mismatch", "before_validity", "expired"), 0)
    if require_range:
        reasons.update(unknown_recorded_range=0, range_outside_scope=0)
    if require_planned_range:
        reasons["recorded_range_differs_from_plan"] = 0
    if capture_bounds:
        reasons["straddles_validity"] = 0
    if withdrawals_path is not None:
        reasons["withdrawn"] = 0
        if capture_bounds:
            reasons["straddles_withdrawal"] = 0
    asof_reasons = dict.fromkeys(("available_before_decision", "not_available_before_decision",
                                  "ambiguous_availability", "missing_read_metadata",
                                  "unknown_certificate", "missing_decision_receipt",
                                  "missing_certificate_receipt"), 0)
    combined_eligible = 0
    if withdrawal_asof_gate:
        notice_reasons = dict.fromkeys(("no_effect_on_read", "known_before_decision",
                                       "not_known_before_decision", "ambiguous_notice",
                                       "missing_decision_receipt", "missing_withdrawal_receipt"), 0)
        asof_capture_reasons = dict.fromkeys((*reasons, "indeterminate_withdrawal"), 0)
        asof_eligible = 0
    if read_order_gate:
        read_order_reasons = dict.fromkeys(("received_before_decision_after_capture",
                                          "impossible_read_receipt_order", "ambiguous_read_receipt_order",
                                          "missing_read_metadata", "missing_decision_receipt",
                                          "missing_read_receipt"), 0)
        eligible_with_received_read = 0
    for key, (scope, expected_range) in roster.items():
        if asof_gate:
            if key not in evidence:
                availability = "missing_read_metadata"
            elif evidence[key][2] not in known_ids:
                availability = "unknown_certificate"
            elif key not in decision_receipts:
                availability = "missing_decision_receipt"
            elif evidence[key][2] not in certificate_receipts:
                availability = "missing_certificate_receipt"
            else:
                availability = certificate_asof(
                    certificate_receipts[evidence[key][2]], decision_receipts[key])
            asof_reasons[availability] += 1
        capture_window = None
        if key not in evidence:
            status = "missing_read_metadata"
        else:
            earliest, latest, cert, recorded_range = evidence[key]
            cert_scope = (cert, scope)
            if cert not in known_ids:
                status = "unknown_certificate"
            elif cert_scope not in known_scopes:
                status = "scope_mismatch"
            elif require_range and recorded_range.casefold() == "unknown":
                status = "unknown_recorded_range"
            elif require_planned_range and recorded_range != expected_range:
                status = "recorded_range_differs_from_plan"
            else:
                scope_key = cert_scope + (recorded_range,) if require_range else cert_scope
                if scope_key not in certificates:
                    status = "range_outside_scope"
                else:
                    start, end = certificates[scope_key]
                    capture_window = earliest, latest, start, end
                    status = capture_validity(*capture_window, withdrawals.get(cert))
        reasons[status] += 1
        if asof_gate and status == "valid" and availability == "available_before_decision":
            combined_eligible += 1
        if withdrawal_asof_gate:
            without_withdrawal = (capture_validity(*capture_window)
                                  if capture_window is not None else status)
            notice_status, possible = withdrawal_asof(
                status, without_withdrawal,
                withdrawal_receipts.get(cert) if capture_window is not None else None,
                decision_receipts.get(key))
            notice_reasons[notice_status] += 1
            asof_status = possible[0] if len(possible) == 1 else "indeterminate_withdrawal"
            asof_capture_reasons[asof_status] += 1
            if asof_status == "valid" and availability == "available_before_decision":
                asof_eligible += 1
        if read_order_gate:
            if key not in evidence:
                read_order = "missing_read_metadata"
            elif key not in decision_receipts:
                read_order = "missing_decision_receipt"
            elif key not in read_receipts:
                read_order = "missing_read_receipt"
            else:
                read_order = read_receipt_order(evidence[key][:2], read_receipts[key],
                                                decision_receipts[key])
            read_order_reasons[read_order] += 1
            applicable_status = asof_status if withdrawal_asof_gate else status
            if (applicable_status == "valid" and availability == "available_before_decision"
                    and read_order == "received_before_decision_after_capture"):
                eligible_with_received_read += 1
    result = {"planned_reads": len(roster), "reads_by_status": reasons}
    if asof_gate:
        result.update(certificate_availability_by_status=asof_reasons,
                      valid_and_available_reads=combined_eligible)
    if withdrawal_asof_gate:
        result.update(withdrawal_notice_by_status=notice_reasons,
                      capture_validity_asof_by_status=asof_capture_reasons,
                      valid_and_available_asof_reads=asof_eligible)
    if read_order_gate:
        result.update(read_receipt_order_by_status=read_order_reasons,
                      valid_and_available_with_received_read=eligible_with_received_read)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Supply trusted scope rows and explicitly linked read metadata. "
        "Validity uses [from_utc, until_utc); do not round ambiguous capture times. "
        "The unknown marker is case-insensitive and cannot establish scope or certificate identity. "
        "This does not authenticate certificates or establish measurement accuracy."
    ))
    parser.add_argument("--roster", required=True, type=Path,
                        help="CSV: read_id,instrument,channel,measurand")
    parser.add_argument("--evidence", required=True, type=Path,
                        help="CSV: read_id,capture_utc,certificate")
    parser.add_argument("--certificates", required=True, type=Path,
                        help="CSV: certificate,instrument,channel,measurand,from_utc,until_utc")
    parser.add_argument("--require-recorded-range", action="store_true",
                        help="require a final range column in evidence and certificates, using the same "
                             "independently documented range identifiers; use unknown only for evidence")
    parser.add_argument("--require-planned-range", action="store_true",
                        help="require the roster's final expected_range column and exact recorded match; "
                             "implies --require-recorded-range even for multi-range certificates")
    parser.add_argument("--capture-time-bounds", action="store_true",
                        help="replace capture_utc with capture_earliest_utc,capture_latest_utc; "
                             "use independently established closed UTC bounds, not rounded point times")
    parser.add_argument("--subsecond-utc", action="store_true",
                        help="allow 1–9 fractional UTC digits (or whole seconds) in all timing fields; "
                             "default accepts whole UTC seconds only")
    parser.add_argument("--withdrawals", type=Path,
                        help="independent whole-certificate withdrawal CSV: certificate,withdrawn_from_utc; "
                             "one effective UTC instant per known certificate, applying to every scope and range")
    parser.add_argument("--certificate-receipts", type=Path,
                        help="CSV: certificate,available_earliest_utc,available_latest_utc; "
                             "closed bounds on independent first availability to the frozen decision process")
    parser.add_argument("--decision-receipts", type=Path,
                        help="CSV: read_id,decision_earliest_utc,decision_latest_utc; "
                             "closed bounds, certificate must be available strictly earlier")
    parser.add_argument("--withdrawal-receipts", type=Path,
                        help="optional historical gate; CSV: certificate,notice_earliest_utc,notice_latest_utc; "
                             "requires withdrawals, certificate receipts and decision receipts")
    parser.add_argument("--read-receipts", type=Path,
                        help="require capture <= receipt < evaluation decision; closed registry "
                             "CSV: read_id,received_earliest_utc,received_latest_utc; "
                             "requires certificate and decision receipts")
    args = parser.parse_args()
    try:
        result = audit(args.roster, args.evidence, args.certificates,
                       require_range=args.require_recorded_range, capture_bounds=args.capture_time_bounds,
                       withdrawals_path=args.withdrawals, require_planned_range=args.require_planned_range,
                       subsecond_utc=args.subsecond_utc,
                       certificate_receipts_path=args.certificate_receipts,
                       decision_receipts_path=args.decision_receipts,
                       withdrawal_receipts_path=args.withdrawal_receipts,
                       read_receipts_path=args.read_receipts)
    except (OSError, csv.Error, ValueError):
        parser.exit(2, "invalid calibration metadata: check input schemas and declarations\n")
    print(json.dumps(result, sort_keys=True))
    eligible = result.get("valid_and_available_asof_reads",
                          result.get("valid_and_available_reads", result["reads_by_status"]["valid"]))
    return int(result.get("valid_and_available_with_received_read", eligible) != result["planned_reads"])


if __name__ == "__main__":
    raise SystemExit(main())
