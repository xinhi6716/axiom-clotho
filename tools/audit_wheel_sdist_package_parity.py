#!/usr/bin/env python3
"""Check that pinned Clotho wheel and sdist ship identical package source bytes.

Scope: Python source under groupbench/ and mlworkflow/, and every mlworkflow
vendor resource; not generated build metadata or other repository files. The
sdist must have one named top-level directory. Neither archive is extracted or
executed. Agreement does not prove either archive came from a trusted checkout.
"""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct
import tarfile
import zipfile
import zlib

ROOTS = {"groupbench", "mlworkflow"}
VENDOR = "mlworkflow/_vendor/"
LEDGER = VENDOR + "manifest.json"
REQUIRED = {root + "/__init__.py" for root in ROOTS} | {LEDGER}
MAX_ARCHIVE = 40 * 1024**2
MAX_TAR = 48 * 1024**2
MAX_MEMBERS = 12_000
MAX_CENTRAL = 2 * 1024**2
MAX_FILE = 8 * 1024**2
MAX_SELECTED = 24 * 1024**2
BLOCK = 256 * 1024
SHA = re.compile(r"[0-9a-f]{64}")
SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,127}")
EOCD = struct.Struct("<4s4H2IH")


def safe_parts(name, directory=False):
    if directory:
        name = name.removesuffix("/")
    pieces = name.split("/")
    if len(name) > 512 or any(not SEGMENT.fullmatch(p) or p.endswith(".") for p in pieces):
        raise ValueError(f"unsupported archive path: {name!r}")
    return pieces


def is_scope(path):
    pieces = path.split("/")
    return (len(pieces) >= 2 and pieces[0] in ROOTS
            and (path.endswith(".py") or path.startswith(VENDOR)))


def stream_hash(source):
    digest = sha256()
    for block in iter(lambda: source.read(BLOCK), b""):
        digest.update(block)
    return digest.hexdigest()


@contextmanager
def pinned(path, digest):
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        raise ValueError("expected lowercase archive SHA-256")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_ARCHIVE:
            raise ValueError("expected bounded regular archive")
        if stream_hash(source) != digest:
            raise ValueError(f"archive SHA-256 mismatch: {path}")
        source.seek(0)
        yield source, before.st_size
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("archive changed during audit")


class CappedTar:
    def __init__(self, source):
        self.source = source
        self.remaining = MAX_TAR

    def read(self, size):
        data = self.source.read(min(size, self.remaining + 1))
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("expanded sdist exceeds byte limit")
        return data


class Files:
    def __init__(self):
        self.items = {}
        self.seen = set()
        self.total = 0
        self.ledger = None

    def visit(self, name, directory):
        canonical = name.casefold()
        if canonical in self.seen:
            raise ValueError(f"duplicate or case-aliased archive entry: {name!r}")
        self.seen.add(canonical)
        if len(self.seen) > MAX_MEMBERS:
            raise ValueError("archive member count exceeds limit")
        if directory and (name in REQUIRED or (is_scope(name) and name.endswith(".py"))):
            raise ValueError(f"expected package file, got directory: {name!r}")

    def add(self, path, size, open_member):
        if not is_scope(path):
            return
        if not 0 <= size <= min(MAX_FILE, MAX_SELECTED - self.total):
            raise ValueError("package file or aggregate size exceeds limit")
        self.total += size
        with open_member() as source:
            payload = source.read(size + 1)
        if len(payload) != size:
            raise ValueError(f"package file size differs: {path!r}")
        self.items[path] = (len(payload), sha256(payload).hexdigest())
        if path == LEDGER:
            self.ledger = payload


def wheel_files(source, size):
    # Check the standard EOCD before ZipFile materializes the central directory.
    end_offset = max(0, size - EOCD.size - 65535)
    source.seek(end_offset)
    tail = source.read()
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 0 or len(tail) - offset < EOCD.size:
        raise ValueError("wheel lacks a standard ZIP end record")
    _, disk, original, present, count, length, central, comment = EOCD.unpack_from(tail, offset)
    if (disk or original or present != count or count > MAX_MEMBERS or length > MAX_CENTRAL
            or central + length != end_offset + offset or EOCD.size + comment != len(tail) - offset):
        raise ValueError("wheel ZIP directory exceeds supported bounds")
    found = Files()
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        if len(infos) != count:
            raise ValueError("wheel central directory entry count differs")
        for info in infos:
            directory = info.is_dir()
            parts = safe_parts(info.orig_filename, directory)
            name = "/".join(parts)
            found.visit(name, directory)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if info.filename != info.orig_filename or mode not in (
                    0, stat.S_IFDIR if directory else stat.S_IFREG):
                raise ValueError(f"unsupported wheel member type: {info.orig_filename!r}")
            if not directory:
                if is_scope(name) and (info.flag_bits & 1 or info.compress_type not in (
                        zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("unsupported wheel package compression")
                found.add(name, info.file_size, lambda: archive.open(info))
    return found


def sdist_files(source, root):
    found = Files()
    with gzip.GzipFile(fileobj=source, mode="rb") as gz:
        limited = CappedTar(gz)
        with tarfile.open(fileobj=limited, mode="r|") as archive:
            for info in archive:
                parts = safe_parts(info.name, info.isdir())
                if parts[0] != root or (len(parts) == 1 and not info.isdir()):
                    raise ValueError(f"sdist entry outside expected root: {info.name!r}")
                name = "/".join(parts)
                found.visit(name, info.isdir())
                if not info.isdir():
                    if not info.isfile() or info.issparse():
                        raise ValueError(f"unsupported sdist member type: {info.name!r}")
                    if len(parts) >= 3 and parts[1] == "src":
                        found.add("/".join(parts[2:]), info.size, lambda: archive.extractfile(info))
        # Verify gzip integrity and charge trailing bytes to the same budget.
        while limited.read(BLOCK):
            pass
    return found


def unique_fields(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError("duplicate vendor manifest field")
        obj[key] = val
    return obj


def ledger_missing_or_mismatched(files):
    if files.ledger is None:
        return []
    ledger = json.loads(files.ledger.decode("utf-8"), object_pairs_hook=unique_fields)
    if (not isinstance(ledger, dict) or ledger.get("schema_version") != "ml-workflow-components-v1"
            or not isinstance(ledger.get("components"), list) or not ledger["components"]):
        raise ValueError("unsupported Clotho vendor manifest")
    expected = {}
    for component in ledger["components"]:
        if not isinstance(component, dict) or not isinstance(component.get("component"), str):
            raise ValueError("invalid vendor manifest component")
        key = component["component"]
        if len(safe_parts(key)) != 1:
            raise ValueError("invalid vendor component prefix")
        rows = component.get("files")
        if not isinstance(rows, list) or not rows:
            raise ValueError("vendor manifest has no listed component files")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise ValueError("invalid vendor manifest path")
            path = VENDOR + key + "/" + "/".join(safe_parts(row["path"]))
            size, digest = row.get("bytes"), row.get("sha256")
            if (path in expected or type(size) is not int or not 0 <= size <= MAX_FILE
                    or not isinstance(digest, str) or not SHA.fullmatch(digest)):
                raise ValueError("invalid or duplicate vendor manifest entry")
            expected[path] = (size, digest)
    present = {path for path in files.items if path.startswith(VENDOR) and path != LEDGER}
    return sorted((present - expected.keys()) | {
        path for path in expected if files.items.get(path) != expected[path]
    })


def audit(wheel, wheel_pin, sdist, sdist_pin, root):
    if len(safe_parts(root)) != 1:
        raise ValueError("expected exact single-component sdist root")
    with pinned(wheel, wheel_pin) as (source, size):
        built = wheel_files(source, size)
    with pinned(sdist, sdist_pin) as (source, _):
        original = sdist_files(source, root)
    both = built.items.keys() & original.items.keys()
    defects = {
        "wheel_only": sorted(built.items.keys() - original.items.keys()),
        "sdist_only": sorted(original.items.keys() - built.items.keys()),
        "byte_difference": sorted(k for k in both if built.items[k] != original.items[k]),
        "wheel_required_missing": sorted(REQUIRED - built.items.keys()),
        "sdist_required_missing": sorted(REQUIRED - original.items.keys()),
        "wheel_vendor_ledger_difference": ledger_missing_or_mismatched(built),
        "sdist_vendor_ledger_difference": ledger_missing_or_mismatched(original),
    }
    return {"scope": "CLOTHO_WHEEL_SDIST_PACKAGE_SOURCE_PARITY", "status":
            "DIFFERENT" if any(defects.values()) else "PARITY", "sdist_root": root,
            "wheel_sha256": wheel_pin, "sdist_sha256": sdist_pin,
            "wheel_count": len(built.items), "sdist_count": len(original.items), **defects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wheel", "sdist"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--sdist-root", required=True)
    args = parser.parse_args()
    try:
        report = audit(args.wheel, args.expected_wheel_sha256, args.sdist,
                       args.expected_sdist_sha256, args.sdist_root)
    except (OSError, EOFError, ValueError, RuntimeError, tarfile.TarError, zipfile.BadZipFile,
            zlib.error) as exc:
        parser.exit(2, f"wheel/sdist audit failed: {exc}\n")
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0 if report["status"] == "PARITY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
