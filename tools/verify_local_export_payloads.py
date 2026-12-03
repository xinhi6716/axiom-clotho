"""Check actual offline export bytes against a validated EasyEXPERT receipt manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

if __package__:
    from .audit_local_export_receipts import CAP, SHA, read_manifest, reconcile, unique_keys
else:
    from audit_local_export_receipts import CAP, SHA, read_manifest, reconcile, unique_keys


def signature(status: os.stat_result) -> tuple[int, ...]:
    return (status.st_dev, status.st_ino, status.st_size,
            status.st_mtime_ns, status.st_ctime_ns)


class HashBudget:
    """Conservative reservation against files actually opened for hashing."""

    def __init__(self, limit: int):
        self.limit = limit
        self.reserved = 0

    def reserve(self, size: int) -> bool:
        if size > self.limit - self.reserved:
            return False
        self.reserved += size
        return True


def verify_file(folder_fd: int, receipt: dict, *,
                fingerprints: dict[str, tuple[int, ...]] | None = None,
                hash_budget: HashBudget | None = None) -> dict:
    name = receipt["file_name"]
    row = {**receipt, "actual_sha256": None, "size_bytes": None}
    try:
        # Reject links and non-regular entries before opening; repeat the file type
        # check on the descriptor to catch replacement between stat and open.
        named = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
        if not stat.S_ISREG(named.st_mode):
            return {**row, "status": "not_regular_file"}
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder_fd)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return {**row, "status": "not_regular_file"}
            if signature(named) != signature(before):
                return {**row, "status": "changed_during_read"}
            remaining = before.st_size
            if hash_budget is not None and not hash_budget.reserve(remaining):
                return {**row, "size_bytes": remaining, "status": "not_hashed_byte_budget"}
            digest = hashlib.sha256()
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    return {**row, "status": "changed_during_read"}
                digest.update(block)
                remaining -= len(block)
            if stream.read(1):
                return {**row, "status": "changed_during_read"}
            after = os.fstat(stream.fileno())
            try:
                still_named = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
            except FileNotFoundError:
                return {**row, "status": "changed_during_read"}
            if signature(before) != signature(after) or signature(before) != signature(still_named):
                return {**row, "status": "changed_during_read"}
        if fingerprints is not None:
            fingerprints[name] = signature(before)
        actual = digest.hexdigest()
        return {**row, "actual_sha256": actual, "size_bytes": before.st_size,
                "status": "verified" if actual == receipt["sha256"] else "sha256_mismatch"}
    except FileNotFoundError:
        return {**row, "status": "missing_file"}
    except OSError as exc:
        return {**row, "status": "unreadable_file", "errno": exc.errno}


INVENTORY_ENTRY_CAP = 4096


def inspect_inventory(folder_fd: int, expected: set[str]) -> dict:
    """Inspect flat directory names and entry types without following links."""
    by_folded_name = {name.casefold(): {name} for name in expected}
    seen: set[str] = set()
    non_regular = []
    unreadable = []
    with os.scandir(folder_fd) as entries:
        for entry in entries:
            if len(seen) >= INVENTORY_ENTRY_CAP:
                raise ValueError(f"strict inventory exceeds {INVENTORY_ENTRY_CAP} directory entries")
            name = entry.name
            seen.add(name)
            by_folded_name.setdefault(name.casefold(), set()).add(name)
            try:
                mode = entry.stat(follow_symlinks=False).st_mode
            except OSError as exc:
                unreadable.append({"file_name": name, "errno": exc.errno})
            else:
                if not stat.S_ISREG(mode):
                    non_regular.append(name)
    return {
        "listed_entries": len(seen),
        "missing_declared_entries": sorted(expected - seen),
        "undeclared_entries": sorted(seen - expected),
        "casefold_collisions": sorted(sorted(names) for names in by_folded_name.values()
                                      if len(names) > 1),
        "non_regular_entries": sorted(non_regular),
        "unreadable_entries": sorted(unreadable, key=lambda row: row["file_name"]),
    }


def recheck_fingerprints(folder_fd: int, fingerprints: dict[str, tuple[int, ...]]) -> dict:
    """Compare current names to the metadata of the bytes previously hashed."""
    changed = []
    unreadable = []
    for name, original in fingerprints.items():
        try:
            status = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
        except FileNotFoundError:
            changed.append(name)
        except OSError as exc:
            unreadable.append({"file_name": name, "errno": exc.errno})
        else:
            if not stat.S_ISREG(status.st_mode) or signature(status) != original:
                changed.append(name)
    return {"changed_after_hashing": sorted(changed),
            "unreadable_after_hashing": sorted(unreadable, key=lambda row: row["file_name"])}


def recheck_selected_path(path: Path, expected: tuple[int, int]) -> dict:
    """Check whether the named directory still leads to the opened object."""
    try:
        selected = os.stat(path, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return {"selected_path_rebound": True, "selected_path_stat_error": None}
    except OSError as exc:
        return {"selected_path_rebound": False, "selected_path_stat_error": exc.errno}
    return {
        "selected_path_rebound": (not stat.S_ISDIR(selected.st_mode)
                                  or (selected.st_dev, selected.st_ino) != expected),
        "selected_path_stat_error": None,
    }


def verify(manifest: dict, payload_dir: Path, *, strict_inventory: bool = False,
           distinct_files: bool = False, distinct_content: bool = False,
           different_paired_formats: bool = False,
           expected_plan_sha256: str | None = None,
           max_hash_bytes: int | None = None,
           minimum_payload_bytes: dict[str, int] | None = None) -> dict:
    if max_hash_bytes is not None and (type(max_hash_bytes) is not int or max_hash_bytes < 0):
        raise ValueError("maximum hashed byte budget must be a nonnegative integer")
    minimums = {} if minimum_payload_bytes is None else minimum_payload_bytes
    if (not isinstance(minimums, dict) or minimums.keys() - {"native", "csv"}
            or any(type(n) is not int or n < 1 for n in minimums.values())):
        raise ValueError("minimum payload byte floors must be positive integers for native or csv")
    budget = HashBudget(max_hash_bytes) if max_hash_bytes is not None else None
    ledger = reconcile(manifest, expected_plan_sha256=expected_plan_sha256)
    # Dirfd-relative opens prevent a later replacement of the selected directory
    # pathname from directing checks to unrelated bytes. No insecure fallback.
    if (not all(hasattr(os, attr) for attr in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK"))
            or not {os.open, os.stat} <= os.supports_dir_fd
            or os.stat not in os.supports_follow_symlinks):
        raise ValueError("requires POSIX directory-relative no-follow support")
    if strict_inventory and os.scandir not in os.supports_fd:
        raise ValueError("strict inventory requires directory-descriptor scanning")
    fd = os.open(payload_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    inventory = None
    final_fingerprints = {}
    selection = {}
    fingerprints: dict[str, tuple[int, ...]] = {}
    recheck = (strict_inventory or distinct_files or different_paired_formats
               or distinct_content or bool(minimums))
    try:
        if recheck:
            before = signature(os.fstat(fd))
        if strict_inventory:
            expected = {item["file_name"] for item in manifest["exports"]}
            inventory = inspect_inventory(fd, expected)
        options = {}
        if recheck:
            options["fingerprints"] = fingerprints
        if budget is not None:
            options["hash_budget"] = budget
        rows = [verify_file(fd, item, **options) for item in manifest["exports"]]
        if recheck:
            final_fingerprints = recheck_fingerprints(fd, fingerprints)
            # A retained descriptor still points to the original object even
            # when an ancestor moved and the named target now opens other bytes.
            selection = recheck_selected_path(payload_dir, before[:2])
        if inventory is not None:
            inventory.update(final_fingerprints)
            inventory.update(selection)
            inventory["changed_during_verification"] = before != signature(os.fstat(fd))
            inventory["complete"] = not any(value for key, value in inventory.items()
                                            if key != "listed_entries")
    finally:
        os.close(fd)
    verified = sum(row["status"] == "verified" for row in rows)
    all_verified = bool(rows) and verified == len(rows)
    report = {
        "receipt_ledger_complete": ledger["complete"],
        "declared_payloads": len(rows),
        "verified_payloads": verified,
        "all_declared_payloads_verified": all_verified,
        "complete": ledger["complete"] and all_verified,
        "payloads": rows,
    }
    changed = set(final_fingerprints.get("changed_after_hashing", ())) | {
        row["file_name"] for row in final_fingerprints.get("unreadable_after_hashing", ())
    }
    if (distinct_content or minimums) and not (strict_inventory or distinct_files or different_paired_formats):
        report["payload_post_hash_binding"] = final_fingerprints
    if recheck and not strict_inventory:
        still_selected = not any(selection.values())
        report["payload_directory_binding"] = {**selection, "complete": still_selected}
        report["complete"] = report["complete"] and still_selected
    if budget is not None:
        report["hash_byte_budget"] = {
            "limit_bytes": budget.limit,
            "reserved_bytes": budget.reserved,
            "skipped_payloads": sum(row["status"] == "not_hashed_byte_budget" for row in rows),
        }
    for field in ("result_plan_sha256", "result_plan_hash_compared"):
        if field in ledger:
            report[field] = ledger[field]
    if inventory is not None:
        report["strict_inventory"] = inventory
        report["complete"] = report["complete"] and inventory["complete"]
    if distinct_files:
        by_identity: dict[tuple[int, int], list[str]] = {}
        for name, fingerprint in fingerprints.items():
            dev, ino = fingerprint[:2]
            if ino != 0:
                by_identity.setdefault((dev, ino), []).append(name)
        aliases = sorted(sorted(group) for group in by_identity.values() if len(group) > 1)
        identified = {name for group in by_identity.values() for name in group}
        unverified = sorted(row["file_name"] for row in rows if row["file_name"] not in identified)
        distinct = (bool(rows) and not aliases and not unverified
                    and not any(final_fingerprints.values()))
        report["distinct_declared_files"] = {
            "aliased_basenames": aliases,
            "unknown_identity_basenames": unverified,
            **final_fingerprints,
            "complete": distinct,
        }
        report["complete"] = report["complete"] and distinct
    if minimums:
        below = []
        unknown = []
        for row in rows:
            if row["kind"] not in minimums:
                continue
            if row["status"] != "verified" or row["file_name"] in changed:
                unknown.append(row["file_name"])
            elif row["size_bytes"] < minimums[row["kind"]]:
                below.append({"file_name": row["file_name"], "kind": row["kind"],
                              "actual_bytes": row["size_bytes"]})
        size_complete = bool(rows) and not below and not unknown
        report["minimum_payload_sizes"] = {
            "requirement_bytes_by_kind": dict(sorted(minimums.items())),
            "below_minimum": sorted(below, key=lambda row: row["file_name"]),
            "unverified_basenames": sorted(unknown),
            "complete": size_complete,
        }
        report["complete"] = report["complete"] and size_complete
    if distinct_content:
        by_content: dict[tuple[str, str], list[str]] = {}
        skipped = []
        for row in rows:
            if row["status"] != "verified" or row["file_name"] in changed:
                skipped.append(row["file_name"])
                continue
            by_content.setdefault((row["kind"], row["actual_sha256"]), []).append(row["file_name"])
        duplicates = sorted(sorted(group) for group in by_content.values() if len(group) > 1)
        complete = bool(rows) and not duplicates and not skipped
        report["distinct_payload_content"] = {
            "same_kind_duplicate_basenames": duplicates,
            "unverified_basenames": sorted(skipped),
            "complete": complete,
        }
        report["complete"] = report["complete"] and complete
    if different_paired_formats:
        pairs: dict[str, dict[str, dict]] = {item["result_id"]: {} for item in manifest["results"]}
        for row in rows:
            pairs[row["result_id"]][row["kind"]] = row
        copied = []
        unavailable = []
        for result_id, pair in sorted(pairs.items()):
            kinds = ("native", "csv")
            lacking = [kind for kind in kinds
                       if kind not in pair or pair[kind]["status"] != "verified"
                       or pair[kind]["file_name"] in changed]
            if lacking:
                unavailable.append({"result_id": result_id, "unverified_kinds": lacking})
            elif pair["native"]["actual_sha256"] == pair["csv"]["actual_sha256"]:
                copied.append({"result_id": result_id, "native_file_name": pair["native"]["file_name"],
                               "csv_file_name": pair["csv"]["file_name"]})
        paired_complete = bool(pairs) and not copied and not unavailable
        report["different_paired_formats"] = {
            "identical_digest_pairs": copied,
            "unverified_pairs": unavailable,
            "result_pairs_examined": len(pairs),
            "scope": "SAME_RESULT_VERIFIED_HASHES_NOT_FORMAT_VALIDATION",
            **final_fingerprints,
            "complete": paired_complete,
        }
        report["complete"] = report["complete"] and paired_complete
    return report


def verify_manifest_bytes(raw: bytes, payload_dir: Path, *,
                          expected_manifest_sha256: str | None = None,
                          **options) -> dict:
    """Bind the exact bytes parsed below to an independently stored receipt digest."""
    if len(raw) > CAP:
        raise ValueError("receipt manifest exceeds 64 KiB")
    if expected_manifest_sha256 is not None:
        if SHA.fullmatch(expected_manifest_sha256) is None:
            raise ValueError("expected receipt manifest SHA-256 must be 64 lowercase hex digits")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_manifest_sha256:
            raise ValueError("receipt manifest byte SHA-256 does not match")
    report = verify(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys),
                    payload_dir, **options)
    if expected_manifest_sha256 is not None:
        report["receipt_manifest_sha256"] = digest
        report["receipt_manifest_hash_compared"] = True
    return report


def verify_manifest_path(manifest_path: Path, payload_dir: Path, *,
                         recheck_manifest_path: bool = False, **options) -> dict:
    """Optionally compare the current manifest bytes to the verified snapshot."""
    raw = read_manifest(manifest_path)
    report = verify_manifest_bytes(raw, payload_dir, **options)
    if recheck_manifest_path:
        try:
            current = read_manifest(manifest_path)
        except (OSError, ValueError):
            status = "unavailable_at_recheck"
        else:
            status = "unchanged_bytes" if current == raw else "changed_bytes"
        matched = status == "unchanged_bytes"
        report["receipt_manifest_path_recheck"] = {
            "scope": "NAMED_MANIFEST_BYTES_NOT_ATOMIC_CUSTODY",
            "status": status,
            "complete": matched,
        }
        report["complete"] = report["complete"] and matched
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("payload_dir", type=Path)
    parser.add_argument("--strict-inventory", action="store_true",
                        help="require the whole flat directory to match the declared payloads")
    parser.add_argument("--distinct-files", action="store_true",
                        help="require distinct filesystem objects with each name rechecked after hashing")
    parser.add_argument("--distinct-content", action="store_true",
                        help="require different verified bytes across exports of the same kind")
    parser.add_argument("--different-paired-formats", action="store_true",
                        help="require different verified native and CSV hashes for each logical result")
    parser.add_argument("--expected-result-plan-sha256",
                        help="independently stored SHA-256 of the canonical pre-acquisition result plan")
    parser.add_argument("--expected-manifest-sha256",
                        help="independently stored SHA-256 of the exact final receipt manifest bytes")
    parser.add_argument("--recheck-manifest-path", action="store_true",
                        help="re-read the named bounded manifest after checking all payloads")
    parser.add_argument("--max-hash-bytes", type=int,
                        help="limit cumulative declared payload bytes admitted for hashing")
    parser.add_argument("--minimum-native-bytes", type=int,
                        help="require verified native files to have at least this many bytes")
    parser.add_argument("--minimum-csv-bytes", type=int,
                        help="require verified CSV files to have at least this many bytes")
    args = parser.parse_args()
    minimums = {kind: n for kind, n in (("native", args.minimum_native_bytes),
                                      ("csv", args.minimum_csv_bytes)) if n is not None}
    try:
        report = verify_manifest_path(
            args.manifest, args.payload_dir, recheck_manifest_path=args.recheck_manifest_path,
            strict_inventory=args.strict_inventory,
            distinct_files=args.distinct_files, distinct_content=args.distinct_content,
            different_paired_formats=args.different_paired_formats,
            expected_plan_sha256=args.expected_result_plan_sha256,
            expected_manifest_sha256=args.expected_manifest_sha256,
            max_hash_bytes=args.max_hash_bytes, minimum_payload_bytes=minimums)
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"export payload verification unavailable: {exc}\n")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
