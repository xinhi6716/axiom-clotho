#!/usr/bin/env python3
"""Verify one offline Quick Test receipt and replay its exact tagged I/V projection.

This binds declared result/record identifiers, acquired-file bytes and ordered
projection rows. The native archive remains opaque: this does not authenticate
the receipt, prove that the archive and tabular file were co-acquired, infer
instrument status, or establish a shared timebase. Generate the derivative with
normalize_easyexpert_iv.py, exact channel/delimiter flags, --source-line-end
and --require-declared-extent; retain its UTF-8 bytes without spreadsheet
resaving. Pin the receipt and derivative digests independently. Supported
raw/derivative files are flat, exactly named and at most 32 MiB each.

For a predeclared projection, freeze a separate JSON object before examining
output and independently pin its bytes with --projection-plan-sha256. The
object must match projection_recipe in the report exactly, including attempt,
result and record IDs, selected channels, delimiter, and conversion contract.
Without a plan, VERIFIED means replay at the supplied settings only, not
agreement with a frozen channel selection.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import stat

if __package__:
    from .audit_local_export_receipts import NAME, RESERVED, SHA, ident, read_manifest, reconcile, unique_keys
    from .normalize_easyexpert_iv import DELIMITERS, convert
    from .normalize_iv_csv import _decode_measurement
else:
    from audit_local_export_receipts import NAME, RESERVED, SHA, ident, read_manifest, reconcile, unique_keys
    from normalize_easyexpert_iv import DELIMITERS, convert
    from normalize_iv_csv import _decode_measurement

BYTE_LIMIT = 32 * 1024 * 1024
PROJECTION_CONTRACT = "clotho/easyexpert-tagged-si-declared-extent-source-line-end/v1"


def projection_recipe(result, *, voltage, current, delimiter, status, time_channel):
    return dict(
        contract=PROJECTION_CONTRACT,
        attempt_id=result["attempt_id"], result_id=result["result_id"],
        record_id=result["record_id"], voltage=voltage, current=current,
        delimiter=delimiter, status=status, time_channel=time_channel,
    )


def _frozen_projection(plan):
    names = {"contract", "attempt_id", "result_id", "record_id", "voltage",
             "current", "delimiter", "status", "time_channel"}
    if type(plan) is not dict or set(plan) != names:
        raise ValueError("invalid frozen projection plan fields")
    for key in ("attempt_id", "result_id", "record_id"):
        if type(plan[key]) is not str:
            raise ValueError("invalid frozen projection identifier")
        ident(plan[key])
    for key in ("voltage", "current", "status", "time_channel"):
        name = plan[key]
        if name is None and key in {"status", "time_channel"}:
            continue
        if type(name) is not str or not name or not name.strip():
            raise ValueError("invalid frozen projection channel name")
    if type(plan["contract"]) is not str or not plan["contract"]:
        raise ValueError("invalid frozen projection contract")
    if plan["delimiter"] not in DELIMITERS.values():
        raise ValueError("invalid frozen projection delimiter")
    return plan


def _fingerprint(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _snapshot(path):
    """One bounded read; reject links and changed files, never re-open for replay."""
    selected = path.lstat()
    if not stat.S_ISREG(selected.st_mode):
        raise ValueError("NOT_REGULAR")
    if selected.st_size > BYTE_LIMIT:
        raise ValueError("BYTE_LIMIT_EXCEEDED")
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
             getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags)
    try:
        meta = os.fstat(fd)
        stamp = _fingerprint(meta)
        if not stat.S_ISREG(meta.st_mode) or _fingerprint(selected) != stamp:
            raise ValueError("FILE_CHANGED")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(BYTE_LIMIT + 1)
        if len(data) > BYTE_LIMIT:
            raise ValueError("BYTE_LIMIT_EXCEEDED")
        if (len(data) != meta.st_size or _fingerprint(os.fstat(fd)) != stamp or
                _fingerprint(path.lstat()) != stamp):
            raise ValueError("FILE_CHANGED")
        return data, (meta.st_dev, meta.st_ino) if meta.st_ino else None
    finally:
        os.close(fd)


def _safe_name(name):
    return NAME.fullmatch(name) is not None and not RESERVED.fullmatch(name.split(".", 1)[0].rstrip())


def audit(directory, receipt, result_id, normalized_name, normalized_sha256, *,
          voltage, current, delimiter=",", status=None, time_channel=None,
          expected_result_plan_sha256=None, expected_attempt_count_plan_sha256=None,
          frozen_projection=None):
    if not _safe_name(normalized_name) or SHA.fullmatch(normalized_sha256) is None:
        raise ValueError("normalized file requires a safe flat filename and lowercase SHA-256")
    ident(result_id)
    if frozen_projection is not None:
        _frozen_projection(frozen_projection)
    ledger = reconcile(receipt, expected_result_plan_sha256,
                       expected_attempt_count_plan_sha256=expected_attempt_count_plan_sha256)
    result = next((row for row in receipt["results"] if row["result_id"] == result_id), None)
    report = {
        "schema": "clotho/easyexpert-offline-receipt-chain/v1",
        "scope": "DECLARED_IDENTITY_AND_EXACT_OFFLINE_REPLAY_NOT_NATIVE_ATTESTATION",
        "result_id": result_id, "status": "HOLD", "issues": [],
        "native_archive_parsed": False, "ordered_projection_verified": False,
        "selected_rows": None, "status_rows_unknown": None,
        "receipt_complete": ledger["complete"],
        "projection_plan_status": "NOT_PROVIDED" if frozen_projection is None else "NOT_EVALUATED",
        "projection_recipe": None,
    }
    issues = report["issues"]
    if result is None:
        issues.append({"stage": "receipt", "reason": "RESULT_NOT_DECLARED"})
        return report
    report.update(attempt_id=result["attempt_id"], record_id=result["record_id"])
    recipe = projection_recipe(result, voltage=voltage, current=current, delimiter=delimiter,
                               status=status, time_channel=time_channel)
    report["projection_recipe"] = recipe
    if frozen_projection is not None:
        mismatches = sorted(key for key in recipe if recipe[key] != frozen_projection[key])
        if mismatches:
            report.update(status="CONTRADICTED", projection_plan_status="MISMATCH")
            issues.append({"stage": "projection_plan", "reason": "FROZEN_PROJECTION_MISMATCH",
                           "fields": mismatches})
            return report
        report["projection_plan_status"] = "MATCH"
    attempt = next(a for a in ledger["attempt_ledger"] if a["attempt_id"] == result["attempt_id"])
    if attempt["problems"]:
        issues.append({"stage": "receipt", "reason": "ATTEMPT_UNRECONCILED",
                       "problems": attempt["problems"]})

    # The supplied normalized output is a derivative, not another raw export.
    if any(row["file_name"].casefold() == normalized_name.casefold() for row in receipt["exports"]):
        raise ValueError("normalized file must be distinct from every raw export")
    stages = {row["kind"]: (row["file_name"], row["sha256"])
              for row in receipt["exports"] if row["result_id"] == result_id}
    stages["normalized"] = normalized_name, normalized_sha256
    directory = Path(directory)
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("export directory must be a directory, not a link")

    candidates = {name.casefold(): [] for name, _ in stages.values()}
    for child in directory.iterdir():
        if child.name.casefold() in candidates:
            candidates[child.name.casefold()].append(child)
    data, seen_files = {}, {}
    contradiction = False
    for stage in ("native", "csv", "normalized"):
        if stage not in stages:
            issues.append({"stage": stage, "reason": "EXPORT_NOT_DECLARED"})
            continue
        name, digest = stages[stage]
        matches = candidates[name.casefold()]
        if len(matches) > 1:
            issues.append({"stage": stage, "reason": "CASEFOLD_AMBIGUOUS_PATH"})
            continue
        if not matches:
            issues.append({"stage": stage, "reason": "PATH_MISSING"})
            continue
        if matches[0].name != name:
            issues.append({"stage": stage, "reason": "PATH_CASE_MISMATCH"})
            continue
        try:
            raw, file_id = _snapshot(matches[0])
        except FileNotFoundError:
            issues.append({"stage": stage, "reason": "PATH_MISSING"})
            continue
        except OSError:
            issues.append({"stage": stage, "reason": "PATH_UNREADABLE"})
            continue
        except ValueError as exc:
            issues.append({"stage": stage, "reason": str(exc)})
            continue
        if file_id is not None and file_id in seen_files:
            issues.append({"stage": stage, "reason": "RAW_OR_DERIVATIVE_ALIASED",
                           "other_stage": seen_files[file_id]})
            contradiction = True
        if file_id is not None:
            seen_files.setdefault(file_id, stage)
        if hashlib.sha256(raw).hexdigest() != digest:
            issues.append({"stage": stage, "reason": "SHA256_MISMATCH"})
            contradiction = True
        # Native bytes are intentionally not retained or parsed.
        elif stage != "native":
            data[stage] = raw

    if {"csv", "normalized"} <= data.keys():
        projected = io.StringIO(newline="")
        try:
            with _decode_measurement(io.BytesIO(data["csv"])) as tagged:
                count = convert(tagged, projected, voltage=voltage, current=current,
                                status=status, time_channel=time_channel, delimiter=delimiter,
                                include_source_line_end=True, require_declared_extent=True)
        except (UnicodeError, csv.Error, ValueError):
            issues.append({"stage": "replay", "reason": "TAGGED_PROJECTION_INVALID"})
            contradiction = True
        else:
            replay = projected.getvalue()
            if replay.encode("utf-8") != data["normalized"]:
                issues.append({"stage": "replay", "reason": "NORMALIZED_BYTES_DIFFER_FROM_REPLAY"})
                contradiction = True
            else:
                report.update(ordered_projection_verified=True, selected_rows=count)
                if status is None:
                    report["status_rows_unknown"] = count
                else:
                    rows = csv.reader(io.StringIO(replay, newline=""), strict=True)
                    position = next(rows).index("status_raw")
                    report["status_rows_unknown"] = sum(not row[position].strip() for row in rows)

    report["status"] = "CONTRADICTED" if contradiction else "HOLD" if issues else "VERIFIED"
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("export_directory", type=Path)
    p.add_argument("--receipt-sha256", required=True, help="Independently pinned receipt bytes")
    p.add_argument("--result-id", required=True)
    p.add_argument("--normalized-file-name", required=True)
    p.add_argument("--normalized-sha256", required=True)
    p.add_argument("--delimiter", choices=DELIMITERS, required=True)
    p.add_argument("--voltage", required=True)
    p.add_argument("--current", required=True)
    p.add_argument("--status", help="Exact optional raw status channel, not an interpretation")
    p.add_argument("--time-channel", help="Exact optional time channel with declared unit and extent")
    p.add_argument("--expected-result-plan-sha256")
    p.add_argument("--expected-attempt-count-plan-sha256")
    p.add_argument("--projection-plan", type=Path,
                   help="Predeclared JSON projection_recipe, separate from the export receipt")
    p.add_argument("--projection-plan-sha256", help="Independent pin of the projection-plan bytes")
    args = p.parse_args(argv)
    try:
        if (args.projection_plan is None) != (args.projection_plan_sha256 is None):
            raise ValueError("projection plan and independent pin are required together")
        plan = None
        if args.projection_plan is not None:
            raw_plan = read_manifest(args.projection_plan)
            expected = args.projection_plan_sha256
            if SHA.fullmatch(expected) is None or hashlib.sha256(raw_plan).hexdigest() != expected:
                raise ValueError("projection plan SHA-256 mismatch or invalid lowercase digest")
            plan = _frozen_projection(json.loads(raw_plan.decode("utf-8-sig"),
                                                 object_pairs_hook=unique_keys))
        raw = read_manifest(args.receipt)
        if SHA.fullmatch(args.receipt_sha256) is None or hashlib.sha256(raw).hexdigest() != args.receipt_sha256:
            raise ValueError("receipt SHA-256 mismatch or invalid lowercase digest")
        receipt = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
        report = audit(args.export_directory, receipt, args.result_id, args.normalized_file_name,
                       args.normalized_sha256, voltage=args.voltage, current=args.current,
                       delimiter=DELIMITERS[args.delimiter], status=args.status,
                       time_channel=args.time_channel,
                       expected_result_plan_sha256=args.expected_result_plan_sha256,
                       expected_attempt_count_plan_sha256=args.expected_attempt_count_plan_sha256,
                       frozen_projection=plan)
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2, f"offline receipt chain unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "VERIFIED")


if __name__ == "__main__":
    raise SystemExit(main())
