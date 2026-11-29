"""Bounded, read-only byte-integrity checks for fixed supported bundle inventories.

Payloads are never parsed, executed, rendered, or deserialized. A successful
check is not an authenticated origin, scientific validation, or atomic snapshot.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat


MAX_CHECKSUM_BYTES = 16 * 1024
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024
PREDICTION_FILES = frozenset({"manifest.json", "predictions.csv"})
EVALUATION_FILES = PREDICTION_FILES | {"report.html", "summary.json"}
TEMPORAL_FILES = frozenset({"temporal_result.json"})
_SAFE_OPEN_SUPPORTED = (
    os.name == "posix"
    and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
)


@dataclass(frozen=True)
class VerificationResult:
    bundle_type: str
    files: tuple[str, ...]
    total_bytes: int


@contextmanager
def _open_run_directory(run_dir):
    """Pin the selected directory without following any symlink component."""
    if not _SAFE_OPEN_SUPPORTED:
        raise ValueError("Safe verification requires POSIX no-follow and directory-relative file access; this platform is unsupported.")
    path = Path(run_dir)
    if len(os.fsencode(path)) > 4096 or len(path.parts) > 256:
        raise ValueError("Run-directory path exceeds the verification size limit.")
    if ".." in path.parts or path.anchor not in ("", "/"):
        raise ValueError("Use a direct run-directory path without '..' or a network-style root.")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    flags |= getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path.anchor or ".", flags)
    try:
        parts = path.parts[1:] if path.anchor else path.parts
        for part in parts:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _check_regular(info, name, limit):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Bundle file {name} must be a regular, non-symlink file.")
    if info.st_size > limit:
        raise ValueError(f"Bundle file {name} exceeds the {limit}-byte verification limit.")


def _read_file(directory_fd, name, limit, *, collect=False):
    """Read only a fixed expected basename, with both size and stream bounds."""
    # Checking before open avoids opening known devices/FIFOs. O_NONBLOCK and
    # the second check prevent a swapped FIFO from blocking or being read.
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    _check_regular(before, name, limit)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(name, flags, dir_fd=directory_fd)
    try:
        opened = os.fstat(fd)
        _check_regular(opened, name, limit)
        if _signature(opened) != _signature(before):
            raise ValueError(f"Bundle file {name} changed before verification; retry with an idle directory.")
        digest, chunks, size = hashlib.sha256(), [], 0
        while True:
            chunk = os.read(fd, min(READ_CHUNK_BYTES, limit - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise ValueError(f"Bundle file {name} exceeds the {limit}-byte verification limit.")
            digest.update(chunk)
            if collect:
                chunks.append(chunk)
        after = os.fstat(fd)
        if size != opened.st_size or _signature(after) != _signature(opened):
            raise ValueError(f"Bundle file {name} changed during verification; retry with an idle directory.")
    finally:
        os.close(fd)
    return digest.hexdigest(), size, b"".join(chunks), _signature(after)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("checksums.json contains duplicate object keys.")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ValueError("checksums.json must contain strict JSON without non-finite constants.")


def _checksum_records(raw):
    try:
        checksums = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                               parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("checksums.json must contain a bounded, valid UTF-8 JSON object.") from exc
    if not isinstance(checksums, dict) or set(checksums) != {"algorithm", "files"}:
        raise ValueError("checksums.json must contain exactly algorithm and files.")
    if checksums["algorithm"] != "sha256":
        raise ValueError("checksums.json algorithm must be sha256.")
    records = checksums["files"]
    if not isinstance(records, dict) or set(records) not in (PREDICTION_FILES, EVALUATION_FILES, TEMPORAL_FILES):
        raise ValueError("checksums.json must list exactly a supported prediction, evaluation or temporal inventory; other paths are forbidden.")
    for digest in records.values():
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("checksums.json digests must be 64 lowercase hexadecimal SHA-256 characters.")
    return records


def _reject_stale_evaluation(directory_fd):
    for name in sorted(EVALUATION_FILES - PREDICTION_FILES):
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        raise ValueError("Prediction bundle contains unverified evaluation artifacts; use a separate run directory.")


def _reject_stale_temporal(directory_fd):
    for name in sorted(EVALUATION_FILES):
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        raise ValueError("Temporal bundle contains unverified legacy artifacts; use a separate run directory.")


def verify_bundle(run_dir, *, expected_checksums_sha256=None) -> VerificationResult:
    """Verify exact writer file sets without loading models or reading sources.

    The checksum file is capped at 16 KiB, and each of at most four payloads at
    64 MiB. Unexpected files are neither opened nor verified. Prediction bundles
    must not contain stale report.html or summary.json entries. Temporal bundles
    reject all four known legacy payload names without parsing their own payload. No writes occur.
    An optional independently recorded manifest digest pins its exact bytes.
    Directory/payload races detected by metadata checks fail, but this is not a
    lock or a guarantee of a filesystem-atomic snapshot under concurrent mutation.
    """
    if expected_checksums_sha256 is not None and (
            not isinstance(expected_checksums_sha256, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected_checksums_sha256) is None):
        raise ValueError("Expected checksum manifest digest must be exactly 64 hexadecimal SHA-256 characters.")
    with _open_run_directory(run_dir) as directory_fd:
        digest, _, raw, signature = _read_file(directory_fd, "checksums.json", MAX_CHECKSUM_BYTES, collect=True)
        if expected_checksums_sha256 is not None and digest != expected_checksums_sha256.lower():
            raise ValueError("checksums.json does not match the independently supplied SHA-256.")
        records = _checksum_records(raw)
        bundle_type = ("prediction" if set(records) == PREDICTION_FILES else
                       "temporal_evaluation" if set(records) == TEMPORAL_FILES else "evaluation")
        if bundle_type == "prediction":
            _reject_stale_evaluation(directory_fd)
        elif bundle_type == "temporal_evaluation":
            _reject_stale_temporal(directory_fd)
        signatures = {"checksums.json": signature}
        total_bytes = 0
        for name in sorted(records):
            actual, size, _, signature = _read_file(directory_fd, name, MAX_PAYLOAD_BYTES)
            if actual != records[name]:
                raise ValueError(f"SHA-256 mismatch for {name}; bundle byte integrity failed.")
            signatures[name] = signature
            total_bytes += size
        # Also notice entries replaced after they were read. This still cannot
        # prevent changes after a check or provide whole-directory atomicity.
        for name, signature in signatures.items():
            if _signature(os.stat(name, dir_fd=directory_fd, follow_symlinks=False)) != signature:
                raise ValueError(f"Bundle file {name} changed during verification; retry with an idle directory.")
        if bundle_type == "prediction":
            _reject_stale_evaluation(directory_fd)
        elif bundle_type == "temporal_evaluation":
            _reject_stale_temporal(directory_fd)
    return VerificationResult(bundle_type, tuple(sorted(records)), total_bytes)


MAX_ZIP_BYTES = 16 * 1024 * 1024
MAX_ZIP_EXPANDED_BYTES = 128 * 1024 * 1024
MAX_ZIP_MEMBERS = 1024
MAX_ZIP_MANIFEST_BYTES = 1024 * 1024


def _zip_relative_parts(name):
    if (type(name) is not str or not 1 <= len(name) <= 1024
            or "\\" in name or ":" in name or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in name)):
        raise ValueError("Invalid relative ZIP member name")
    parts = name.split("/")
    if any(not part or part in (".", "..") for part in parts):
        raise ValueError("Invalid relative ZIP member name")
    return parts


def _decode_zip_inventory(raw):
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                     parse_constant=_reject_constant)
    if (type(doc) is not dict or set(doc) != {"schema_version", "members"}
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or type(doc["members"]) is not list or not 1 <= len(doc["members"]) <= MAX_ZIP_MEMBERS):
        raise ValueError("Invalid ZIP inventory")
    files, directories = {}, set()
    for record in doc["members"]:
        if type(record) is not dict or set(record) != {"path", "size_bytes"}:
            raise ValueError("Invalid ZIP inventory record")
        name, size = record["path"], record["size_bytes"]
        parts = _zip_relative_parts(name)
        if name in files or type(size) is not int or not 0 <= size <= MAX_ZIP_EXPANDED_BYTES:
            raise ValueError("Duplicate or invalid ZIP inventory record")
        files[name] = size
        directories.update("/".join(parts[:end]) for end in range(1, len(parts)))
    total = sum(files.values())
    if files.keys() & directories or total > MAX_ZIP_EXPANDED_BYTES:
        raise ValueError("ZIP inventory is inconsistent or exceeds the expanded-byte limit")
    return files, directories, total


def _read_regular_input(path, limit):
    path = Path(path)
    if path.name in ("", ".", ".."):
        raise ValueError("Expected an explicit regular file")
    with _open_run_directory(path.parent) as directory_fd:
        _, _, raw, _ = _read_file(directory_fd, path.name, limit, collect=True)
    return raw


def audit_zip_payloads(archive_path, manifest_path):
    """Inspect an explicitly declared local ZIP without extraction or semantics."""
    from io import BytesIO
    from struct import unpack
    from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

    expected, allowed_dirs, total = _decode_zip_inventory(
        _read_regular_input(manifest_path, MAX_ZIP_MANIFEST_BYTES))
    raw = _read_regular_input(archive_path, MAX_ZIP_BYTES)
    # Bound the number of members before constructing ZipFile's directory.
    # Restrict to standard comment-free, single-volume archives here; never
    # silently repair offsets or recover members from malformed containers.
    if len(raw) < 22 or not raw.startswith(b"PK\x03\x04"):
        raise ValueError("Invalid ZIP structure")
    marker, disk, cd_disk, disk_count, count, size, offset, comment = unpack("<4s4H2LH", raw[-22:])
    if (marker != b"PK\x05\x06" or disk != 0 or cd_disk != 0 or disk_count != count
            or not 1 <= count <= MAX_ZIP_MEMBERS or comment != 0 or offset + size != len(raw) - 22
            or size > (MAX_ZIP_MEMBERS * (46 + 1024 + 4096))):
        raise ValueError("Unsupported ZIP directory")
    # A declared member count alone does not bound the parser if the actual
    # central directory has more entries. Validate bounded records first.
    cursor = offset
    for _ in range(count):
        if cursor + 46 > len(raw) - 22 or raw[cursor:cursor+4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP directory record")
        name_size, extra_size, comment_size = unpack("<3H", raw[cursor+28:cursor+34])
        if not 1 <= name_size <= 1024 or extra_size > 4096 or comment_size != 0:
            raise ValueError("Unsupported ZIP directory record")
        cursor += 46 + name_size + extra_size
    if cursor != len(raw) - 22:
        raise ValueError("ZIP directory count mismatch")

    empty = all_nul = 0
    with ZipFile(BytesIO(raw)) as archive:
        seen, files = set(), []
        for info in archive.infolist():
            name = info.orig_filename
            directory = name.endswith("/")
            path = name[:-1] if directory else name
            _zip_relative_parts(path)
            kind = stat.S_IFMT(info.external_attr >> 16) if info.create_system == 3 else 0
            if (name != info.filename or info.volume != 0 or path in seen or info.flag_bits & 1
                    or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                    or (info.compress_type == ZIP_STORED and info.compress_size != info.file_size)
                    or kind not in (0, stat.S_IFDIR if directory else stat.S_IFREG)
                    or (info.external_attr & 16 and not directory)):
                raise ValueError("Unsupported ZIP member type or encoding")
            seen.add(path)
            if directory:
                if path not in allowed_dirs or info.file_size != 0 or info.CRC != 0:
                    raise ValueError("Unexpected ZIP directory")
                with archive.open(info) as payload:
                    if payload.read(1):
                        raise ValueError("Directory entry must not contain payload data")
                continue
            if expected.get(path) != info.file_size:
                raise ValueError("ZIP file does not match the expected inventory")
            files.append(info)
        if len(files) != len(expected):
            raise ValueError("ZIP file inventory is incomplete")

        for info in files:
            length, has_nonzero = 0, False
            with archive.open(info) as payload:
                while chunk := payload.read(READ_CHUNK_BYTES):
                    length += len(chunk)
                    if length > info.file_size:
                        raise ValueError("ZIP expansion exceeded its declared length")
                    has_nonzero |= chunk.count(0) != len(chunk)
            if length != info.file_size:
                raise ValueError("ZIP file length is inconsistent")
            empty += length == 0
            all_nul += length > 0 and not has_nonzero
    return {
        "schema_id": "mlcalc.zip_payload_audit", "schema_version": 1,
        "claim_scope": "declared_sizes_and_payload_presence_only",
        "n_expected_files": len(expected), "expanded_file_bytes": total,
        "n_empty_files": empty, "n_all_nul_files": all_nul,
        "n_nonzero_files": len(expected) - empty - all_nul,
    }


MAX_NUMERIC_CSV_BYTES = 16 * 1024 * 1024
MAX_NUMERIC_CSV_ROWS = 20_000
MAX_NUMERIC_CSV_COLUMNS = 100
MAX_NUMERIC_CSV_CONTRACT_BYTES = 64 * 1024
MAX_NUMERIC_CSV_ROSTER_BYTES = 8 * 1024 * 1024


def _csv_identity(value):
    return (type(value) is str and 1 <= len(value) <= 256 and value == value.strip()
            and not any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in value))


def _numeric_csv_roster(path, columns, expected_rows):
    raw = _read_regular_input(path, MAX_NUMERIC_CSV_ROSTER_BYTES)
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                     parse_constant=_reject_constant)
    if (type(doc) is not dict or set(doc) != {"schema_version", "key_column", "expected_row_keys"}
            or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or not _csv_identity(doc["key_column"]) or doc["key_column"] not in columns):
        raise ValueError("Invalid numeric CSV row roster")
    keys = doc["expected_row_keys"]
    if type(keys) is not list or len(keys) != expected_rows or not all(map(_csv_identity, keys)):
        raise ValueError("Invalid numeric CSV row keys")
    unique = set(keys)
    if len(unique) != len(keys):
        raise ValueError("Duplicate numeric CSV row keys")
    return columns.index(doc["key_column"]), unique


def audit_numeric_csv(csv_path, contract_path, *, expected_row_roster=None):
    """Check a frozen CSV shape and exact decimal fields, never emit values."""
    import csv
    from io import StringIO

    from .quantity_contract import QuantityDeclaration, normalize_decimal_tokens

    raw_contract = _read_regular_input(contract_path, MAX_NUMERIC_CSV_CONTRACT_BYTES)
    contract = json.loads(raw_contract.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant)
    if (type(contract) is not dict
            or set(contract) != {"schema_version", "columns", "numeric_columns", "expected_rows"}
            or type(contract["schema_version"]) is not int or contract["schema_version"] != 1
            or type(contract["expected_rows"]) is not int
            or not 1 <= contract["expected_rows"] <= MAX_NUMERIC_CSV_ROWS):
        raise ValueError("Invalid numeric CSV contract")
    columns, numeric = contract["columns"], contract["numeric_columns"]

    def names(items):
        return (type(items) is list and 1 <= len(items) <= MAX_NUMERIC_CSV_COLUMNS
                and all(map(_csv_identity, items))
                and len(set(items)) == len(items))

    if not names(columns) or not names(numeric) or not set(numeric) <= set(columns):
        raise ValueError("Invalid numeric CSV column roster")

    roster = (None if expected_row_roster is None
              else _numeric_csv_roster(expected_row_roster, columns, contract["expected_rows"]))
    raw_csv = _read_regular_input(csv_path, MAX_NUMERIC_CSV_BYTES)
    if b"\x00" in raw_csv:
        raise ValueError("NUL bytes are not accepted in CSV")
    reader = csv.reader(StringIO(raw_csv.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != columns:
        raise ValueError("CSV header disagrees with declared order")
    positions = tuple(columns.index(name) for name in numeric)
    grammar = QuantityDeclaration("csv_value", "decimal_token", "literal", "caller_declared",
                                  "dimensionless", "1")
    count = 0
    for row in reader:
        count += 1
        if count > contract["expected_rows"] or len(row) != len(columns):
            raise ValueError("CSV record count or width disagrees with contract")
        if roster is not None:
            key_position, remaining = roster
            key = row[key_position]
            if key not in remaining:
                raise ValueError("CSV row keys disagree with the frozen roster")
            remaining.remove(key)
        normalize_decimal_tokens([row[i] for i in positions], grammar)
    if count != contract["expected_rows"] or (roster is not None and roster[1]):
        raise ValueError("CSV record count disagrees with contract")

    report = {
        "schema_id": "mlcalc.numeric_csv_audit", "schema_version": 1,
        "claim_scope": "declared_csv_shape_and_decimal_syntax_only",
        "n_rows": count, "n_columns": len(columns),
        "n_numeric_columns": len(positions), "n_numeric_cells": count * len(positions),
    }
    if roster is not None:
        report["row_roster_checked"] = "exact_unique_declared_keys"
    return report
