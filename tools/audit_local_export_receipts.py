"""Reconcile an offline Quick Test attempt plan, workspace results and export receipts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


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


def reconcile(data: dict) -> dict:
    if not isinstance(data, dict) or data.keys() != FIELDS.keys():
        raise ValueError("expected planned, observed, results and exports arrays")
    for name, fields in FIELDS.items():
        records = data[name]
        if not isinstance(records, list) or any(
            not isinstance(row, dict) or row.keys() != fields or
            not all(type(v) is int if k == "expected_result_count" else isinstance(v, str)
                    for k, v in row.items()) for row in records
        ):
            raise ValueError(f"invalid {name} array entry")
    plan = {}
    for r in data["planned"]:
        rid, mode = ident(r["attempt_id"]), r["mode"]
        if rid in plan or mode not in {"classic", "application"}:
            raise ValueError("duplicate planned attempt or unknown mode")
        count = r["expected_result_count"]
        if not 1 <= count <= 4096 or (mode == "classic" and count != 1):
            raise ValueError("invalid predeclared result count")
        plan[rid] = mode, count
    if not plan:
        raise ValueError("attempt plan must not be empty")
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
    for aid, (mode, expected_count) in plan.items():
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
        attempts.append({"attempt_id": aid, "mode": mode, "status": status,
                         "workspace_records": len(records), "logical_results": len(children),
                         "expected_logical_results": expected_count,
                         "missing": missing, "problems": problems})
    return {"declared_receipts_only": True, "hash_bytes_verified": False,
            "planned_attempts": len(plan), "observed_attempts": len(observed),
            "workspace_records": len(workspace), "logical_results": len(results),
            "export_format_receipts": len(files), "attempt_ledger": attempts,
            "complete": not any(item["problems"] for item in attempts)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    try:
        with args.manifest.open("rb") as f:
            raw = f.read(CAP + 1)
        if len(raw) > CAP:
            raise ValueError("receipt manifest exceeds 64 KiB")
        report = reconcile(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys))
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2, f"export receipt reconciliation unavailable: {exc}\n")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
