#!/usr/bin/env python3
"""Check a pinned wheel's tags and Requires-Python against a frozen target.

Run with --capture-target on the target interpreter (not the build machine),
save stdout as the target receipt and record its SHA-256 from stderr.
Does not install, resolve dependencies or prove imports.
"""
import argparse
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import zipfile

from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

if __package__:
    from .audit_wheel_console_contract import zip_count, regular, MAX_WHEEL
    from .verify_frozen_zip_payload import open_regular, unique_keys
else:
    from audit_wheel_console_contract import zip_count, regular, MAX_WHEEL
    from verify_frozen_zip_payload import open_regular, unique_keys

MAX_TEXT = 256 * 1024
PIN = re.compile(r"[0-9a-f]{64}")
TAG = re.compile(r"[a-z0-9_]+-[a-z0-9_]+-[a-z0-9_]+")
COMPOUND_TAG = re.compile(r"[a-z0-9_.]+-[a-z0-9_.]+-[a-z0-9_.]+")
PYTHON = re.compile(r"(?:0|[1-9][0-9]{0,3})(?:\.(?:0|[1-9][0-9]{0,3})){2}")


def pin(data, expected):
    if not PIN.fullmatch(expected) or sha256(data).hexdigest() != expected:
        raise ValueError("pinned SHA-256 mismatch")


def valid_target(target):
    if type(target) is not dict or set(target) != {"python_version", "supported_tags"}:
        raise ValueError("expected python_version and supported_tags")
    py, tags = target["python_version"], target["supported_tags"]
    if type(py) is not str or not PYTHON.fullmatch(py):
        raise ValueError("expected final target major.minor.micro")
    if (type(tags) is not list or not 1 <= len(tags) <= 4096
            or any(type(t) is not str or len(t) > 160 or not TAG.fullmatch(t) for t in tags)
            or len(set(tags)) != len(tags)):
        raise ValueError("expected bounded, unique target-supported tags")
    return py, set(tags)


def header(z, path):
    e = z.getinfo(path)
    if not regular(e) or e.file_size > MAX_TEXT:
        raise ValueError(f"invalid wheel metadata member: {path}")
    m = BytesParser(policy=policy.default).parsebytes(z.read(e), headersonly=True)
    if m.defects:
        raise ValueError(f"malformed metadata: {path}")
    return m


def once(m, key, required=True):
    a = m.get_all(key, [])
    if len(a) > 1 or (not a and required):
        raise ValueError(f"missing or duplicate {key}")
    result = str(a[0]).strip() if a else None
    if result == "":
        raise ValueError(f"blank {key}")
    return result


def audit(path, expected_wheel, target):
    py, tags = valid_target(target)
    name, version, build, filename_tag = parse_wheel_filename(path.name)
    # The digest pins archive bytes, not the filename's build label. Keep
    # the original spelling, including leading zeroes in a valid label.
    filename_build = path.name.split("-", 3)[2] if build else None
    if len(filename_tag) > 4096:
        raise ValueError("wheel filename tags exceed budget")
    with open_regular(path) as f:
        raw = f.read(MAX_WHEEL + 1)
        if len(raw) > MAX_WHEEL:
            raise ValueError("wheel exceeds byte budget")
        pin(raw, expected_wheel)
    file = BytesIO(raw)
    count = zip_count(file, len(raw))
    with zipfile.ZipFile(file) as z:
        infos = z.infolist()
        names = [e.filename for e in infos]
        if len(names) != count or len(set(names)) != len(names):
            raise ValueError("duplicate or inconsistent wheel member count")
        roots = {n.split("/",1)[0] for n in names if n.split("/",1)[0].endswith(".dist-info")}
        if len(roots) != 1:
            raise ValueError("expected one wheel dist-info root")
        root = roots.pop()
        parts = root.removesuffix(".dist-info").split("-")
        if len(parts) != 2 or canonicalize_name(parts[0]) != name or Version(parts[1]) != version:
            raise ValueError("dist-info root identity disagrees with filename")
        meta, wheel = header(z,root+"/METADATA"), header(z,root+"/WHEEL")
        if canonicalize_name(once(meta,"Name")) != name or Version(once(meta,"Version")) != version:
            raise ValueError("METADATA identity disagrees with filename")
        if not re.fullmatch(r"1\.[0-9]+",once(wheel,"Wheel-Version")):
            raise ValueError("unsupported wheel format")
        if once(wheel, "Build", False) != filename_build:
            raise ValueError("WHEEL Build disagrees with filename")
        declared_tags = set()
        tag_fields=wheel.get_all("Tag",[])
        if not 1 <= len(tag_fields) <= 4096:
            raise ValueError("invalid WHEEL tag count")
        for tag in tag_fields:
            s = str(tag).strip()
            if len(s)>160 or not COMPOUND_TAG.fullmatch(s) or s.count(".")>20:
                raise ValueError("invalid WHEEL tag")
            group=parse_tag(s)
            if declared_tags & group or len(declared_tags)+len(group)>4096:
                raise ValueError("duplicate or oversized WHEEL tags")
            declared_tags.update(group)
        if declared_tags != filename_tag:
            raise ValueError("WHEEL tags disagree with filename")
        requires = once(meta,"Requires-Python",False)
        matches_py = SpecifierSet(requires or "").contains(py,prereleases=True)
    intersection = sorted(tags & set(map(str,filename_tag)))
    return {"scope":"DECLARED_TARGET_TAGS_AND_REQUIRES_PYTHON_ONLY",
            "status":"DECLARATIONS_COMPATIBLE" if matches_py and intersection else "TARGET_INCOMPATIBLE",
            "wheel_sha256":expected_wheel,"target_python":py,"requires_python":requires,
            "python_compatible":matches_py,"matching_target_tags":intersection}


def capture_target():
    version = sys.version_info
    if version.releaselevel != "final":
        raise ValueError("target capture requires a final interpreter release")
    receipt = {
        "python_version": ".".join(map(str, version[:3])),
        "supported_tags": sorted({str(tag) for tag in sys_tags()}),
    }
    valid_target(receipt)
    raw = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(raw) > MAX_TEXT:
        raise ValueError("target receipt exceeds byte budget")
    return raw


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    p=argparse.ArgumentParser(description=__doc__)
    if args == ["--capture-target"]:
        try:
            receipt = capture_target()
        except (OSError, ValueError) as exc:
            p.exit(2, f"target capture unavailable: {exc}\n")
        # Byte output avoids CRLF translation; the digest identifies what is emitted.
        sys.stdout.buffer.write(receipt)
        sys.stdout.buffer.flush()
        print(f"target_sha256={sha256(receipt).hexdigest()}", file=sys.stderr)
        return 0

    p.add_argument("wheel",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--expected-wheel-sha256",required=True)
    p.add_argument("--expected-target-sha256",required=True)
    a=p.parse_args(args)
    try:
        with open_regular(a.target) as f:
            raw=f.read(MAX_TEXT+1)
        if len(raw)>MAX_TEXT:
            raise ValueError("target receipt exceeds byte budget")
        pin(raw,a.expected_target_sha256)
        target=json.loads(raw,object_pairs_hook=unique_keys)
        result=audit(a.wheel,a.expected_wheel_sha256,target)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile,RecursionError) as e:
        p.exit(2,f"wheel target compatibility unavailable: {e}\n")
    result["target_sha256"]=a.expected_target_sha256
    print(json.dumps(result,sort_keys=True))
    return 0 if result["status"]=="DECLARATIONS_COMPATIBLE" else 1


if __name__=="__main__":
    raise SystemExit(main())
