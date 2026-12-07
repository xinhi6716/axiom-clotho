"""Strict detached JSON bundle for a fitted I–V backbone and correction.

The bundle is an inference input, not a training manifest. It holds only the
registered fitted model states and a support certificate over predeclared
cells. Coefficients and certificate bits may still disclose information about
the training population; this format makes no privacy guarantee.
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re

if __package__:
    from .prepare_portable_ridge_queries import write_new_output
else:
    from prepare_portable_ridge_queries import write_new_output

SCHEMA = "clotho.iv_portable_hybrid_bundle.v1"
_FIELDS = {"schema_version", "backbone", "certificate", "residual",
           "current_scale_a", "shrinkage", "cap_asinh", "voltage_scale_v"}
MAX_BUNDLE_BYTES = 2_000_000
_PIN = re.compile(r"[a-f0-9]{64}")


def _validators():
    if __package__:
        from .iv_portable_native_residual import validate_native
        from .iv_portable_sinh_backbone import validate_backbone
        from .iv_portable_support_certificate import validate_certificate
    else:
        from iv_portable_native_residual import validate_native
        from iv_portable_sinh_backbone import validate_backbone
        from iv_portable_support_certificate import validate_certificate
    return validate_backbone, validate_certificate, validate_native


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("expected finite bundle policy number")
    try:
        ok = math.isfinite(value) and float(value) == value
    except OverflowError:
        ok = False
    if not ok:
        raise ValueError("expected exactly representable finite bundle policy number")
    return float(value)


def validate_bundle(bundle):
    """Validate the state schemas and coordinate compatibility across them."""
    if (type(bundle) is not dict or bundle.keys() != _FIELDS
            or bundle["schema_version"] != SCHEMA):
        raise ValueError("unexpected fitted hybrid bundle schema")
    i_scale, lam, cap, v_scale = map(_number, (
        bundle["current_scale_a"], bundle["shrinkage"], bundle["cap_asinh"],
        bundle["voltage_scale_v"]))
    if i_scale <= 0 or v_scale <= 0 or cap < 0 or not 0 <= lam <= 1:
        raise ValueError("invalid fitted hybrid scale, cap or shrinkage")

    backbone, certificate, residual = (bundle[k] for k in ("backbone", "certificate", "residual"))
    validate_backbone, validate_certificate, validate_native = _validators()
    validate_backbone(backbone)
    validate_certificate(certificate)

    exact_grid = [(r["branch"], Fraction(r["voltage"])) for r in backbone["grid"]]
    planned = [(r["branch"], Fraction(str(_number(r["voltage"]))))
               for r in certificate["grid"]]
    grid = [(b, float(v)) for b, v in exact_grid]
    if exact_grid != planned or len(grid) != len(set(grid)):
        raise ValueError("backbone and certificate must use identical ordered voltage knots")
    if any(abs(v) > v_scale for _, v in grid):
        raise ValueError("grid is outside the frozen voltage scale")
    branches = list(dict.fromkeys(b for b, _ in grid))
    width = backbone["feature_count"]
    if any(len(cell) != width for cell in certificate["cells"]):
        raise ValueError("certificate feature width differs from fitted backbone")
    if lam == 0:
        if residual is not None:
            raise ValueError("baseline-only bundles cannot contain a correction state")
    else:
        if residual is None or cap == 0 or not any(any(bits) for bits in certificate["eligible"]):
            raise ValueError("positive shrinkage requires fitted correction, positive cap and support")
        validate_native(residual, width, branches)
    return bundle


def build_bundle(*, backbone, certificate, residual, current_scale_a, shrinkage,
                 cap_asinh, voltage_scale_v):
    return validate_bundle({
        "schema_version": SCHEMA, "backbone": backbone, "certificate": certificate,
        "residual": residual, "current_scale_a": current_scale_a, "shrinkage": shrinkage,
        "cap_asinh": cap_asinh, "voltage_scale_v": voltage_scale_v,
    })


def bundle_bytes(bundle):
    """Deterministic ASCII JSON; no arbitrary extensions or nonfinite numbers."""
    try:
        raw = (json.dumps(validate_bundle(bundle), sort_keys=True, ensure_ascii=True,
                          separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
    except RecursionError as exc:
        raise ValueError("bundle structure exceeded depth limit") from exc
    if len(raw) > MAX_BUNDLE_BYTES:
        raise ValueError("fitted hybrid bundle exceeds byte limit")
    return raw


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON field in fitted hybrid bundle")
    return out


def _constant(_):
    raise ValueError("nonfinite JSON constant in fitted hybrid bundle")


def load_bundle(raw):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BUNDLE_BYTES:
        raise ValueError("expected bounded fitted hybrid bundle bytes")
    try:
        return validate_bundle(json.loads(raw.decode("ascii"), object_pairs_hook=_unique,
                                          parse_constant=_constant))
    except RecursionError as exc:
        raise ValueError("bundle structure exceeded depth limit") from exc


def write_bundle(path, bundle):
    """Publish validated complete content at a new path and return its pin."""
    raw = bundle_bytes(bundle)
    write_new_output(Path(path), raw)
    return sha256(raw).hexdigest()


def read_bundle(path, expected_sha256):
    """Read pinned bytes from a regular file without following a leaf symlink."""
    import os
    import stat

    if type(expected_sha256) is not str or not _PIN.fullmatch(expected_sha256):
        raise ValueError("expected lowercase SHA-256 pin")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    if not getattr(os, "O_NOFOLLOW", 0) and Path(path).is_symlink():
        raise ValueError("bundle path cannot be a symlink")
    with os.fdopen(os.open(path, flags), "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("bundle source must be a regular file")
        raw = source.read(MAX_BUNDLE_BYTES + 1)
    if len(raw) > MAX_BUNDLE_BYTES or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("fitted hybrid bundle exceeded byte limit or SHA-256 differs")
    return load_bundle(raw)
