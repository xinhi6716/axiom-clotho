"""Reconcile an offline Quick Test attempt plan, workspace results and export receipts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat


CAP = 64 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,126}[A-Za-z0-9_]")
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.I)
SHA = re.compile(r"[0-9a-f]{64}")
FIELDS = {"planned": {"attempt_id", "mode", "expected_result_count"}, "observed": {"attempt_id", "status"},
          "results": {"result_id", "attempt_id", "record_id"},
          "exports": {"result_id", "kind", "file_name", "sha256"}}


def unique_keys(pairs: list[tuple]) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def ident(value: str) -> str:
    if ID.fullmatch(value) is None:
        raise ValueError("invalid opaque identifier")
    return value


def canonical_attempt_count_plan(plan: dict) -> bytes:
    """Compact ASCII JSON of attempt ID/mode/count objects sorted by attempt ID.

    This pre-acquisition policy intentionally cannot bind opaque result IDs
    allocated by the instrument later, or any observation or export.
    """
    ordered = [{"attempt_id": aid, "mode": mode, "expected_result_count": count}
               for aid, (mode, count, _) in sorted(plan.items())]
    return json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode("ascii")


def reconcile(data: dict, expected_plan_sha256: str | None = None, *,
              expected_attempt_count_plan_sha256: str | None = None) -> dict:
    if not isinstance(data, dict) or data.keys() != FIELDS.keys():
        raise ValueError("expected planned, observed, results and exports arrays")
    for name, fields in FIELDS.items():
        records = data[name]
        allowed = (fields, fields | {"expected_result_ids"}) if name == "planned" else (fields,)
        if not isinstance(records, list) or any(
            not isinstance(row, dict) or row.keys() not in allowed or
            not all((type(v) is int if k == "expected_result_count" else
                     isinstance(v, list) and all(isinstance(x, str) for x in v)
                     if k == "expected_result_ids" else isinstance(v, str))
                    for k, v in row.items()) for row in records
        ):
            raise ValueError(f"invalid {name} array entry")
    plan = {}
    pinned = ["expected_result_ids" in r for r in data["planned"]]
    if any(pinned) and not all(pinned):
        raise ValueError("expected result rosters must be declared for all attempts or none")
    frozen_ids = set()
    for r in data["planned"]:
        rid, mode = ident(r["attempt_id"]), r["mode"]
        if rid in plan or mode not in {"classic", "application"}:
            raise ValueError("duplicate planned attempt or unknown mode")
        count = r["expected_result_count"]
        if not 1 <= count <= 4096 or (mode == "classic" and count != 1):
            raise ValueError("invalid predeclared result count")
        ids = None
        if "expected_result_ids" in r:
            declared = [ident(x) for x in r["expected_result_ids"]]
            ids = set(declared)
            if len(declared) != count or len(ids) != count or ids & frozen_ids:
                raise ValueError("expected result roster has wrong count or duplicate identifiers")
            frozen_ids.update(ids)
        plan[rid] = mode, count, ids
    if not plan:
        raise ValueError("attempt plan must not be empty")
    count_plan_fields = {}
    if expected_attempt_count_plan_sha256 is not None:
        count_plan_digest = hashlib.sha256(canonical_attempt_count_plan(plan)).hexdigest()
        if (SHA.fullmatch(expected_attempt_count_plan_sha256) is None or
                count_plan_digest != expected_attempt_count_plan_sha256):
            raise ValueError("predeclared attempt count plan SHA-256 does not match")
        count_plan_fields = {
            "attempt_count_plan_sha256": count_plan_digest,
            "attempt_count_plan_scope": "ATTEMPT_ID_MODE_AND_COUNT_NOT_LOGICAL_RESULT_IDENTITY",
        }
    plan_digest = None
    if frozen_ids:
        # Sort only the plan; reconciliation must not hash observations into the prior.
        ordered = [{"attempt_id": aid, "mode": mode, "expected_result_count": count,
                    "expected_result_ids": sorted(ids)}
                   for aid, (mode, count, ids) in sorted(plan.items())]
        plan_digest = hashlib.sha256(json.dumps(ordered, sort_keys=True,
                                                separators=(",", ":")).encode("ascii")).hexdigest()
    if expected_plan_sha256 is not None and (
            SHA.fullmatch(expected_plan_sha256) is None or plan_digest != expected_plan_sha256):
        raise ValueError("predeclared result plan SHA-256 does not match")
    observed = {}
    for r in data["observed"]:
        rid, status = ident(r["attempt_id"]), r["status"]
        if rid not in plan or rid in observed or status not in {"completed", "failed"}:
            raise ValueError("unplanned or duplicate observed attempt or invalid status")
        observed[rid] = status

    by_attempt = defaultdict(list)
    results, workspace = {}, {}
    for r in data["results"]:
        rid, aid, wid = (ident(r[k]) for k in ("result_id", "attempt_id", "record_id"))
        if rid in results or aid not in plan:
            raise ValueError("duplicate result or unplanned result parent")
        if wid in workspace and workspace[wid] != aid:
            raise ValueError("workspace record is reused across attempts")
        results[rid], workspace[wid] = wid, aid
        by_attempt[aid].append(rid)

    formats = defaultdict(set)
    files = set()
    for r in data["exports"]:
        rid, kind, name, digest = r["result_id"], r["kind"], r["file_name"], r["sha256"]
        if rid not in results or kind not in {"native", "csv"} or kind in formats[rid]:
            raise ValueError("orphan export, unknown format or duplicate result-format receipt")
        if (NAME.fullmatch(name) is None or name.casefold() in files or
                RESERVED.fullmatch(name.split(".", 1)[0].rstrip())):
            raise ValueError("unsafe or colliding flat export filename")
        if SHA.fullmatch(digest) is None:
            raise ValueError("invalid declared SHA-256")
        formats[rid].add(kind)
        files.add(name.casefold())

    attempts = []
    for aid, (mode, expected_count, ids) in plan.items():
        children = by_attempt[aid]
        records = {results[rid] for rid in children}
        missing = [{"result_id": rid, "missing_formats": sorted({"native", "csv"} - formats[rid])}
                   for rid in sorted(children) if formats[rid] != {"native", "csv"}]
        problems = []
        status = observed.get(aid)
        if status != "completed":
            problems.append("missing_attempt_status" if status is None else "failed_attempt")
        if status == "completed" and (len(records) != 1 or
                                       len(children) != expected_count):
            problems.append("unexpected_workspace_result_cardinality")
        if missing:
            problems.append("export_format_missing")
        roster = {}
        if ids is not None:
            roster = {"missing_expected_result_ids": sorted(ids - set(children)),
                      "unexpected_result_ids": sorted(set(children) - ids)}
            if any(roster.values()):
                problems.append("unexpected_logical_result_roster")
        attempts.append({"attempt_id": aid, "mode": mode, "status": status,
                         "workspace_records": len(records), "logical_results": len(children),
                         "expected_logical_results": expected_count,
                         "missing": missing, "problems": problems, **roster})
    return {"declared_receipts_only": True, "hash_bytes_verified": False,
            "planned_attempts": len(plan), "observed_attempts": len(observed),
            "workspace_records": len(workspace), "logical_results": len(results),
            "export_format_receipts": len(files), "attempt_ledger": attempts,
            "complete": not any(item["problems"] for item in attempts),
            **count_plan_fields,
            **({"result_plan_sha256": plan_digest,
                "result_plan_hash_compared": expected_plan_sha256 is not None}
               if plan_digest is not None else {})}


def read_manifest(path: Path) -> bytes:
    """Read a bounded regular-file snapshot, not a stream or special device."""
    def fingerprint(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns)

    selected = path.lstat()
    if not stat.S_ISREG(selected.st_mode):
        raise ValueError("receipt manifest must be a regular file, not a link or stream")
    if selected.st_size > CAP:
        raise ValueError("receipt manifest exceeds 64 KiB")
    # O_NONBLOCK prevents a concurrent last-component swap to a FIFO from
    # blocking before fstat; named links are rejected even when flags lack support.
    flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or fingerprint(selected) != fingerprint(opened):
            raise ValueError("receipt manifest changed before it could be read")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(CAP + 1)
        if len(raw) > CAP:
            raise ValueError("receipt manifest exceeds 64 KiB")
        if (len(raw) != opened.st_size or fingerprint(opened) != fingerprint(os.fstat(fd)) or
                fingerprint(opened) != fingerprint(path.lstat())):
            raise ValueError("receipt manifest changed while being read")
        return raw
    finally:
        os.close(fd)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--expected-result-plan-sha256",
                   help="independently stored SHA-256 of the canonical pre-acquisition result plan")
    p.add_argument("--expected-attempt-count-plan-sha256",
                   help="independently stored SHA-256 of compact sorted-key ASCII JSON: "
                        "list of attempt_id/mode/expected_result_count objects sorted by attempt ID; "
                        "does not pin logical result identifiers")
    args = p.parse_args()
    try:
        raw = read_manifest(args.manifest)
        report = reconcile(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys),
                           args.expected_result_plan_sha256,
                           expected_attempt_count_plan_sha256=args.expected_attempt_count_plan_sha256)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2, f"export receipt reconciliation unavailable: {exc}\n")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
