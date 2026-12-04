#!/usr/bin/env python3
"""Audit pinned wheel console entry metadata without importing or installing it.

This intentionally recognizes an exact, case-sensitive console contract and
unambiguous Python source/module paths only. It does not prove importability,
that an attribute is callable, dependency health, or publisher authenticity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import zipfile
import zlib

if __package__:
    from .verify_frozen_zip_payload import EOCD, open_regular, preflight_directory, unique_keys
else:
    from verify_frozen_zip_payload import EOCD, open_regular, preflight_directory, unique_keys

MAX_WHEEL = 128 * 1024**2
MAX_TEXT = 256 * 1024
MAX_MEMBERS = 4096
SHA = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
DOTTED = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
TARGET = re.compile(rf"({DOTTED})[ \t]*:[ \t]*({DOTTED})", re.ASCII)
GROUP = re.compile(r"\[([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\]")
DIST = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+!-]*-[A-Za-z0-9_][A-Za-z0-9_.+!-]*\.dist-info")


def normalized_target(value):
    m = TARGET.fullmatch(value) if type(value) is str else None
    if not m:
        raise ValueError("console contract requires a module:attribute target without extras")
    return ":".join(m.groups())


def check_script(name):
    if type(name) is not str or not NAME.fullmatch(name) or name.endswith("."):
        raise ValueError("invalid portable console script name")


def expected_contract(plan):
    if type(plan) is not dict or plan.keys() != {"console_scripts"}:
        raise ValueError("invalid console contract")
    declarations = plan["console_scripts"]
    if type(declarations) is not dict or not 1 <= len(declarations) <= 256:
        raise ValueError("expected a nonempty console script mapping")
    out = {}
    for name, target in declarations.items():
        check_script(name)
        out[name] = normalized_target(target)
    if len({k.lower() for k in out}) != len(out):
        raise ValueError("portable console script names have ambiguous case")
    return out


def entry_points(raw):
    section, sections, seen, console = None, set(), set(), {}
    for line in raw.decode("utf-8").splitlines():
        stripped = line.strip(" \t")
        if not stripped or stripped.startswith("#"):
            continue
        if line != line.lstrip(" \t"):
            raise ValueError("indented or multiline entry declaration")
        header = GROUP.fullmatch(stripped)
        if header:
            section = header.group(1)
            if section in sections or section == "DEFAULT":
                raise ValueError("duplicate or DEFAULT entry group")
            sections.add(section)
            continue
        name, sep, value = stripped.partition("=")
        name, value = name.strip(" \t"), value.strip(" \t")
        if section is None or not sep or not name or not value or (section, name) in seen:
            raise ValueError("invalid or duplicate entry point")
        seen.add((section, name))
        if section == "console_scripts":
            check_script(name)
            console[name] = normalized_target(value)
    return console


def verify_pin(raw, pin, label):
    if not SHA.fullmatch(pin) or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"{label} SHA-256 mismatch")


def zip_count(file, size):
    tail_size = min(size, EOCD.size + 65535)
    file.seek(size - tail_size)
    tail = file.read(tail_size)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0 or len(tail) - i < EOCD.size:
        raise ValueError("wheel lacks a standard ZIP trailer")
    count = EOCD.unpack_from(tail, i)[4]
    if not 1 <= count <= MAX_MEMBERS:
        raise ValueError("wheel member count exceeds budget")
    preflight_directory(file, size, count)
    return count


def regular(info):
    return (not info.is_dir() and not info.external_attr & 0x18
            and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG))


def compare_archive(zipped, count, expected):
    entries = zipped.infolist()
    if (len(entries) != count or len({x.filename for x in entries}) != count
            or any(x.orig_filename != x.filename for x in entries)):
        raise ValueError("ambiguous ZIP member inventory")
    top = {x.filename.split("/", 1)[0] for x in entries}
    dist = sorted(p for p in top if p.endswith(".dist-info"))
    members = {x.filename: x for x in entries}
    if len(dist) != 1 or not DIST.fullmatch(dist[0]):
        raise ValueError("expected exactly one wheel metadata directory")
    meta = members.get(f"{dist[0]}/entry_points.txt")
    if (meta is None or not regular(meta) or meta.file_size > MAX_TEXT
            or meta.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
        raise ValueError("missing or invalid entry_points.txt")
    with zipped.open(meta) as stream:
        raw = stream.read(MAX_TEXT + 1)
    if len(raw) != meta.file_size:
        raise ValueError("entry_points.txt size mismatch")
    got = entry_points(raw)
    if got != expected:
        missing = sorted(expected.keys() - got.keys())
        extra = sorted(got.keys() - expected.keys())
        changed = sorted(k for k in got.keys() & expected.keys() if got[k] != expected[k])
        raise ValueError(f"console contract mismatch: missing={missing}, extra={extra}, changed={changed}")

    data = dist[0].removesuffix(".dist-info") + ".data"
    rows = []
    for k in sorted(expected):
        target = got[k]
        name = target.split(":")[0].replace(".", "/")
        prefixes = ("", f"{data}/purelib/", f"{data}/platlib/")
        candidates = [prefix + name + suffix for prefix in prefixes
                      for suffix in (".py", "/__init__.py")
                      if prefix + name + suffix in members]
        if len(candidates) != 1 or not regular(members[candidates[0]]):
            raise ValueError(f"expected one regular source module path for console script {k!r}")
        rows.append({"script": k, "target": target, "target_path": candidates[0]})
    return rows


def audit(wheel, plan, *, wheel_pin, plan_pin):
    with open_regular(plan) as stream:
        raw = stream.read(MAX_TEXT + 1)
    if len(raw) > MAX_TEXT:
        raise ValueError("console contract exceeds byte budget")
    verify_pin(raw, plan_pin, "contract")
    expected = expected_contract(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys))
    with open_regular(wheel) as file:
        before = os.fstat(file.fileno())
        if not 0 < before.st_size <= MAX_WHEEL:
            raise ValueError("wheel exceeds byte budget")
        digest, remaining = hashlib.sha256(), before.st_size
        while remaining:
            block = file.read(min(remaining, 1024**2))
            if not block:
                raise ValueError("wheel changed during verification")
            remaining -= len(block)
            digest.update(block)
        if file.read(1) or not SHA.fullmatch(wheel_pin) or digest.hexdigest() != wheel_pin:
            raise ValueError("wheel SHA-256 mismatch")
        count = zip_count(file, before.st_size)
        with zipfile.ZipFile(file) as zipped:
            rows = compare_archive(zipped, count, expected)
        after = os.fstat(file.fileno())
        if (before.st_size, before.st_ctime_ns, before.st_mtime_ns) != (
                after.st_size, after.st_ctime_ns, after.st_mtime_ns):
            raise ValueError("wheel changed during verification")
    return {"scope": "WHEEL_CONSOLE_METADATA_AND_SOURCE_PATHS_NOT_RUNTIME", "scripts": rows,
            "wheel_sha256": wheel_pin, "plan_sha256": plan_pin}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wheel", "plan"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.wheel, args.plan, wheel_pin=args.expected_wheel_sha256,
                       plan_pin=args.expected_plan_sha256)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(2, f"wheel console audit failed: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
