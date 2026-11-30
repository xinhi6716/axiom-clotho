"""Command-line entry point; inputs and outputs are local files only."""

from __future__ import annotations

import argparse
import codecs
import csv
from contextlib import contextmanager
import hashlib
import io
import json
import os
import stat
from pathlib import Path
import sys

from importlib import import_module as _import_module

from . import __version__, _CATEGORICAL_ENCODINGS as ENCODINGS
from . import _LEGACY_ENCODING as LEGACY, _DOMAIN_STRATEGY as DOMAIN, _GROUP_STRATEGY as GROUP

# Keep legacy module attributes patchable while leaving the raw-byte opener and
# early metadata/byte-verification dispatch independent of numerical/model dependencies.
_DEPENDENCIES = {
    "pd": ("pandas", None),
    "MAX_ROWS": (".data", "MAX_ROWS"),
    "make_materials_fixture": (".data", "make_materials_fixture"),
    "benchmark": (".evaluation", "benchmark"),
    "read_feature_manifest": (".feature_manifest", "read_feature_manifest"),
    "ensure_prediction_output": (".prediction", "ensure_prediction_output"),
    "fit_predict": (".prediction", "fit_predict"),
    "plan_benchmark": (".planning", "plan_benchmark"),
    "plan_prediction": (".planning", "plan_prediction"),
    "verify_bundle": (".verification", "verify_bundle"),
    "validate_evaluation_bundle": (".evaluation_schema", "validate_evaluation_bundle"),
    "validate_prediction_bundle_schema": (".prediction_schema", "validate_prediction_bundle_schema"),
}


def __getattr__(name):
    if name not in _DEPENDENCIES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _DEPENDENCIES[name]
    module = _import_module(module_name, __package__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_DEPENDENCIES))


def _load_dependencies(*names):
    # Unqualified function globals do not invoke module __getattr__. Resolve
    # their dependencies explicitly without replacing an already patched value.
    for name in names:
        if name not in globals():
            __getattr__(name)


MAX_CSV_BYTES = 64 * 1024 * 1024
CSV_READ_CHUNK_BYTES = 64 * 1024

OUTPUT_NAMES = ("report.html", "manifest.json", "summary.json", "predictions.csv", "checksums.json")


class _ReportOptionOnce(argparse.Action):
    """An explicit artifact destination, replacement flag or pin is single-use."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            parser.error(f"{self.option_strings[0]} may only be supplied once")
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)


def _add_protocol(parser, *, outer=True, output=True, domain_selection=False):
    if output:
        parser.add_argument("--out", type=Path, action=_ReportOptionOnce, required=True,
                            help="Local output directory")
    if outer:
        parser.add_argument("--outer-splits", type=int, default=5)
    if domain_selection:
        parser.add_argument("--inner-splits", type=int, default=None,
                            help="Group inner folds (default: 3); omit with leave_one_domain_out")
        parser.add_argument("--domain", help="Training-only domain metadata column; never a predictor")
        parser.add_argument("--inner-strategy", choices=(GROUP, DOMAIN), default=GROUP,
                            help="Inner selection strategy (default: group_kfold). Domain folds are derived from training domains; outer folds still hold out groups.")
    else:
        parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baselines", default="dummy,ridge,extra_trees", help="Comma-separated families: dummy,ridge,extra_trees; optional nystroem_ridge,group_median,group_balanced_ridge (defaults unchanged; group_balanced_ridge requires group_kfold and weights only squared-loss Ridge, not preprocessing)")
    parser.add_argument("--categorical-encoding", choices=ENCODINGS, default=LEGACY,
                        help="Use distinct-v2 to distinguish literal missing-marker strings; default preserves legacy-v1")
    parser.add_argument("--objective", choices=("group_mae", "mae"), default="group_mae")
    if output:
        parser.add_argument("--overwrite", action=_ReportOptionOnce, nargs=0, const=True,
                            help="Replace known output files in --out")


def _add_columns(parser):
    parser.add_argument("--target", required=True)
    parser.add_argument("--group", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--features", help="Optional comma-separated feature allowlist")
    selection.add_argument("--feature", action="append", metavar="COLUMN",
                           help="Repeat for an ordered exact-name allowlist; commas and spaces are literal")
    selection.add_argument("--features-file", type=Path,
                           help="Local version-1 feature_schema.json; use only its model_feature_allowlist")


def protect_input_files(inputs, output_dir):
    """Refuse to replace a source through a direct, symlink, or hardlink alias."""
    for source in inputs:
        for name in OUTPUT_NAMES:
            destination = Path(output_dir) / name
            same_file = destination.exists() and source.exists() and destination.samefile(source)
            if destination.resolve() == source.resolve() or same_file:
                raise ValueError("Output would overwrite an input file; choose a separate --out directory.")


def _check_output_directory(output_dir):
    """Reject already impossible destinations before fitting, without writes.

    This is an early usability check, not a filesystem reservation. Existing
    write-time checks still handle races and permission failures.
    """
    out = Path(output_dir)
    for component in (out, *out.parents):
        if (component.exists() or component.is_symlink()) and not component.is_dir():
            raise ValueError("--out must name a directory, not a file or broken link; "
                             "check the destination and its parent directories.")


@contextmanager
def _open_csv_source(path):
    """Open one regular input; local symlinks remain allowed.

    Pre-open checks reject known special/oversized inputs. Descriptor checks
    reject special/oversized replacements at open. O_NONBLOCK prevents a swapped FIFO from
    waiting where available; this is not a network-filesystem timeout or lock.
    """
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("CSV input must be a regular local file.")
    if before.st_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV exceeds the {MAX_CSV_BYTES:,}-byte input limit.")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("CSV input must be a regular local file.")
        if opened.st_size > MAX_CSV_BYTES:
            raise ValueError(f"CSV exceeds the {MAX_CSV_BYTES:,}-byte input limit.")
        # Transfer descriptor ownership only after fdopen succeeds.
        source = os.fdopen(fd, "rb", buffering=0)
        fd = None
        with source:
            yield source
    finally:
        if fd is not None:
            os.close(fd)


class _HashingReader(io.RawIOBase):
    """Hash only bytes returned to the decoder, without reopening the source."""

    def __init__(self, source, digest):
        super().__init__()
        self.source = source
        self.digest = digest
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        # Read at most one byte beyond the cap to distinguish exact-limit EOF.
        size = min(len(buffer), CSV_READ_CHUNK_BYTES,
                   MAX_CSV_BYTES - self.bytes_read + 1)
        count = self.source.readinto(memoryview(buffer)[:size])
        if count:
            self.bytes_read += count
            if self.bytes_read > MAX_CSV_BYTES:
                raise ValueError(f"CSV exceeds the {MAX_CSV_BYTES:,}-byte input limit.")
            self.digest.update(memoryview(buffer)[:count])
        return count


def _read_csv(path: Path, *, group=None):
    """Keep the existing DataFrame-only interface for CSV input callers."""
    return _read_csv_with_hash(path, group=group)[0]


def _read_csv_with_hash(path: Path, *, group=None, domain=None):
    """Return validated data and SHA-256 of its exact, single-read byte stream.

    Successful validation consumes the stream to EOF, including the BOM and
    ignored blank lines in the digest. Invalid/oversized input returns no hash.
    This binds provenance to the bytes read, not to a later pathname lookup;
    it does not promise filesystem-atomic reads of concurrently edited files.
    """
    _load_dependencies("pd", "MAX_ROWS")
    # pandas may silently use excess fields as an index, shift the remaining
    # values under the wrong names, or pad short records. Validate a bounded
    # snapshot before type inference so those repairs cannot change the data.
    snapshot = io.StringIO(newline="")
    digest = hashlib.sha256()
    with _open_csv_source(path) as source, io.TextIOWrapper(
        _HashingReader(source, digest), encoding="utf-8-sig", newline=""
    ) as handle:
        record_lines = []

        def source_lines():
            for physical_line, line in enumerate(handle, start=1):
                # The downstream pandas C parser can silently truncate fields
                # at NUL, merging group IDs or changing features/targets.
                if "\x00" in line:
                    raise ValueError(
                        f"CSV contains an unsupported NUL character at physical line {physical_line}. "
                        "Re-export the file as a clean UTF-8 CSV."
                    )
                record_lines.append(line)
                yield line

        reader = csv.reader(source_lines(), strict=True)
        try:
            header = next(reader, [])
            if not header or len(set(header)) != len(header) or any(not name.strip() for name in header):
                raise ValueError("CSV must have a non-empty header with unique column names; names cannot be blank.")
            snapshot.write("".join(record_lines))
            record_lines.clear()
            n_rows = 0
            for record in reader:
                raw_record = "".join(record_lines)
                record_lines.clear()
                # Match pandas' blank-line behavior without dropping quoted
                # empty/whitespace values or blank lines inside quoted values.
                if not raw_record.strip(" \t\r\n"):
                    continue
                n_rows += 1
                if n_rows > MAX_ROWS:
                    raise ValueError(f"CSV exceeds the MVP limit of {MAX_ROWS:,} rows.")
                if len(record) != len(header):
                    raise ValueError(
                        f"CSV record ending at physical line {reader.line_num} has {len(record)} fields; "
                        f"the header defines {len(header)}. Use explicit empty fields for missing values "
                        "and quote values containing commas."
                    )
                snapshot.write(raw_record)
        except csv.Error as exc:
            raise ValueError(
                f"CSV could not be parsed near physical line {reader.line_num}. "
                f"Check quoting and the CSV field-size limit ({csv.field_size_limit():,} characters)."
            ) from exc
        except UnicodeDecodeError as exc:
            raise ValueError("CSV must use UTF-8 encoding (an optional UTF-8 BOM is supported).") from exc
    # Group/domain labels are identifiers: preserve leading zeros and literal 'NA'.
    converters = {name: str for name in (group, domain) if name is not None} or None
    snapshot.seek(0)
    # Use binary64 round-trip conversion for inferred floating columns.
    # The default parser can merge adjacent representable decimal inputs.
    frame = pd.read_csv(snapshot, converters=converters, float_precision="round_trip")
    # pandas can interpret a second leading BOM as another encoding marker,
    # then silently rename newly colliding headers (for example g to g.1).
    # Never select target/group/features against a schema different from the
    # raw header whose uniqueness and record widths were checked above.
    if list(frame.columns) != header:
        raise ValueError("CSV column names changed during parsing. "
                         "Re-export the file as UTF-8 with at most one leading BOM "
                         "and unambiguous column names.")
    return frame, digest.hexdigest()


def _read_training(args):
    """Shared CSV/feature-allowlist handling for execution and no-fit plans."""
    frame, source_hash = _read_csv_with_hash(args.csv_path, group=args.group,
                                             domain=getattr(args, "domain", None))
    if args.features_file is not None:
        _load_dependencies("read_feature_manifest")
        features = read_feature_manifest(args.features_file)
    elif getattr(args, "feature", None) is not None:
        features = args.feature
        if any(not name.strip() or "\x00" in name for name in features):
            raise ValueError("--feature requires a nonblank exact column name without NUL characters.")
    elif args.features is not None:
        features = [c.strip() for c in args.features.split(",")]
        if any(not name for name in features):
            raise ValueError("--features requires non-empty comma-separated column names. "
                             "Omit --features only when you intend to use all eligible columns.")
    else:
        features = None
    return frame, features, source_hash


def _add_verify_parser(sub):
    verify = sub.add_parser("verify", help="Check existing bundle SHA-256 byte integrity without fitting or writing",
                            description="Check SHA-256 byte integrity only, not scientific/model correctness. No fitting, writes, or model loading.",
                            epilog="Requires POSIX no-follow file access. Limits: 16 KiB checksums.json; 64 MiB per payload. Exit status: 0 verified, 2 failed.")
    verify.add_argument("run_dir", type=Path, help="Existing evaluation or prediction directory (no symlink components)")
    verify.add_argument("--json", action="store_true", help="Emit one versioned aggregate receipt on stdout")
    verify.add_argument("--expected-checksums-sha256", metavar="HEX", action=_ReportOptionOnce,
                        help="Require checksums.json to match an independently recorded SHA-256")
    return verify


def _verify_main(argv):
    # Use the same declaration as general help, without constructing model parsers.
    root = argparse.ArgumentParser(prog="groupbench")
    parser = _add_verify_parser(root.add_subparsers())
    args = parser.parse_args(argv)
    _load_dependencies("verify_bundle")
    try:
        expected = getattr(args, "expected_checksums_sha256", None)
        options = {} if expected is None else {"expected_checksums_sha256": expected}
        result = verify_bundle(args.run_dir, **options)
        if args.json:
            document = {
                "schema_id": "mlcalc.bundle_byte_verification",
                "schema_version": 1,
                "bundle_type": result.bundle_type,
                "n_verified_files": len(result.files),
                "verified_payload_bytes": result.total_bytes,
                "claim_scope": "listed_payload_bytes_only",
                "authenticity_verified": False,
                "scientific_validity_checked": False,
                "execution_verified": False,
                "atomic_snapshot": False,
            }
            if options:
                document["checksum_manifest_pin_matched"] = True
            print(json.dumps(document, sort_keys=True, allow_nan=False))
            return 0
        print(f"Verified {result.bundle_type} bundle: {len(result.files)} files, {result.total_bytes} payload bytes match checksums.json.")
        if options:
            print("Checksum manifest matches the independently supplied SHA-256.")
        print("Byte integrity only, not scientific/model correctness, authenticity, or proof of execution.")
        print("Unlisted files are not checked. This is not an atomic directory snapshot; verify an idle directory.")
        return 0
    except (ValueError, TypeError, OSError) as exc:
        if args.json:
            print("groupbench: bundle byte verification failed; use verify without --json for details.",
                  file=sys.stderr)
        else:
            print(f"groupbench: {exc}", file=sys.stderr)
        return 2


def _add_group_forward_validate_parser(sub):
    parser = sub.add_parser(
        "validate-group-forward-bundle", allow_abbrev=False,
        help="Check saved temporal predictions and declared plan consistency; zero fits",
        description="Read-only temporal bundle consistency; JSON to stdout, zero fits.",
        epilog="Requires idle POSIX no-follow storage. Not proof of training, provenance or scientific validity.",
    )
    parser.add_argument("run_dir", type=Path, help="Existing saved group-forward evaluation bundle")
    parser.add_argument("--expected-payload-sha256", metavar="HEX", action=_ReportOptionOnce,
                        help="Match temporal_result.json to an independently frozen lowercase SHA-256")
    return parser


def _validate_group_forward_main(argv):
    from dataclasses import asdict

    parser = _add_group_forward_validate_parser(argparse.ArgumentParser(prog="groupbench").add_subparsers())
    args = parser.parse_args(argv)
    from .group_time_saved import GroupForwardBundleError, validate_group_forward_evaluation_bundle
    try:
        result = validate_group_forward_evaluation_bundle(
            args.run_dir, expected_payload_sha256=getattr(args, "expected_payload_sha256", None))
    except GroupForwardBundleError as exc:
        print(exc, file=sys.stderr)
        return 2
    document = {"schema_id": "mlcalc.saved_group_forward_validation", "schema_version": 1, **asdict(result)}
    print(json.dumps(document, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _add_compare_intervals_parser(sub):
    parser = sub.add_parser(
        "compare-intervals", allow_abbrev=False,
        help="Compare two saved interval-score reports' inputs on one matched cohort",
        description="Compare saved prediction intervals as candidate minus reference; no fitting or calibration.",
        epilog="Both input documents must share exact alpha, metadata, roster, groups and observed values.",
    )
    parser.add_argument("reference", type=Path, help="Saved interval reference JSON (arm A)")
    parser.add_argument("candidate", type=Path, help="Saved interval candidate JSON (arm B)")
    return parser


def _compare_intervals_main(argv):
    parser = _add_compare_intervals_parser(argparse.ArgumentParser(prog="groupbench").add_subparsers())
    args = parser.parse_args(argv)
    from .budget_comparison import _read_input
    from .interval_evaluation import compare_saved_interval_scores, load_document
    try:
        a = load_document(_read_input(args.reference))
        b = load_document(_read_input(args.candidate))
        report = compare_saved_interval_scores(a, b)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError):
        # Path or transport errors may contain caller-supplied locations or bytes.
        print("paired interval comparison rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def _add_polarity_mirror_parser(sub):
    parser = sub.add_parser(
        "audit-polarity-mirror", allow_abbrev=False,
        help="Audit exact odd-current symmetry on a frozen voltage-pair roster",
        description="Descriptive matched-voltage polarity audit; exact aggregate JSON, no fitting.",
        epilog="Requires comparable current and voltage units within an independently frozen roster.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("readings", type=Path, nargs="?",
                        help="Local v1 JSON containing matched voltage/current readings")
    source.add_argument("--stdin", action="store_true",
                        help="Read bounded UTF-8 v1 measurement JSON from stdin")
    parser.add_argument("roster", type=Path, help="Separate local v1 JSON with the frozen block-amplitude pairs")
    return parser


def _audit_polarity_mirror_main(argv):
    from dataclasses import asdict
    from fractions import Fraction
    from decimal import InvalidOperation

    from .budget_comparison import _read_input, _read_stdin, load_document
    from .quantity_contract import MAX_VALUES, _audit_validated_polarity_pairs, _polarity_expected_pairs

    parser = _add_polarity_mirror_parser(argparse.ArgumentParser(prog="groupbench").add_subparsers())
    args = parser.parse_args(argv)

    def exact_rows(doc, key, width):
        if (type(doc) is not dict or set(doc) != {"schema_version", key}
                or type(doc["schema_version"]) is not int or doc["schema_version"] != 1):
            raise ValueError("invalid polarity document shape")
        rows = doc[key]
        if (type(rows) is not list or not 1 <= len(rows) <= MAX_VALUES
                or any(type(row) is not list or len(row) != width for row in rows)):
            raise ValueError("invalid polarity row population")
        return [tuple(row) for row in rows]

    try:
        roster = exact_rows(load_document(_read_input(args.roster)), "expected_pairs", 2)
        expected = _polarity_expected_pairs(roster)
        doc = load_document(_read_stdin() if args.stdin else _read_input(args.readings))
        readings = exact_rows(doc, "rows", 5)
        audit = _audit_validated_polarity_pairs(readings, expected)
        report = {
            "schema_id": "mlcalc.polarity_mirror_audit", "schema_version": 1,
            "claim_scope": "descriptive_supplied_pairs_only",
            **{key: str(value) if isinstance(value, Fraction) else value
               for key, value in asdict(audit).items()},
        }
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation, RecursionError):
        print("polarity mirror audit rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def _add_affine_readouts_parser(sub):
    parser = sub.add_parser(
        "audit-affine-readouts", allow_abbrev=False,
        help="Check two readout paths using endpoint standards and a reserved interior standard",
        description="Descriptive exact affine-path audit with a reserved interior check; no model fit.",
        epilog="Standards must be ordered and units comparable; set both tolerances before comparison.",
    )
    parser.add_argument("input", type=Path, help="Local v1 JSON with readings; include the protocol unless supplied separately")
    parser.add_argument(
        "--frozen-protocol", type=Path,
        help="Separate v1 JSON with standards and tolerances; input must then contain only readings",
    )
    return parser


def _audit_affine_readouts_main(argv):
    from dataclasses import asdict
    from decimal import InvalidOperation
    from fractions import Fraction

    from .budget_comparison import _read_input, load_document
    from .quantity_contract import _affine_readout_protocol, compare_affine_readouts

    parser = _add_affine_readouts_parser(argparse.ArgumentParser(prog="groupbench").add_subparsers())
    args = parser.parse_args(argv)
    protocol_fields = {"standards", "max_interior_error", "max_path_difference"}
    readings_fields = {"reference", "comparison"}

    def exact_document(path, fields):
        doc = load_document(_read_input(path))
        if (type(doc) is not dict or set(doc) != fields | {"schema_version"}
                or type(doc["schema_version"]) is not int or doc["schema_version"] != 1):
            raise ValueError("invalid affine readout document")
        return {key: doc[key] for key in fields}

    try:
        if args.frozen_protocol is None:
            params = exact_document(args.input, protocol_fields | readings_fields)
        else:
            params = exact_document(args.frozen_protocol, protocol_fields)
            _affine_readout_protocol(**params)
            params.update(exact_document(args.input, readings_fields))
        audit = compare_affine_readouts(**params)
        report = {
            "schema_id": "mlcalc.affine_readout_audit", "schema_version": 1,
            "claim_scope": "descriptive_supplied_standards_only",
            **{key: str(value) if isinstance(value, Fraction) else value
               for key, value in asdict(audit).items()},
        }
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation, RecursionError):
        print("affine readout audit rejected: invalid or unavailable input", file=sys.stderr)
        return 2
    return 0


def _add_anchor_change_controls_parser(sub):
    parser = sub.add_parser(
        "audit-anchor-change-controls", allow_abbrev=False,
        help="Compare candidate, sham and independent-reference anchor changes",
        description="Descriptive exact paired changes on a frozen block roster; no fitting.",
        epilog="The caller establishes the comparable paths, slots and measurement units.",
    )
    parser.add_argument("readings", type=Path, help="Local v1 JSON with both slots on all three measurement paths")
    parser.add_argument("roster", type=Path, help="Separate local v1 JSON with the frozen expected blocks")
    return parser


def _audit_anchor_change_controls_main(argv):
    from dataclasses import asdict
    from decimal import InvalidOperation

    from .budget_comparison import _read_input, load_document
    from .quantity_contract import MAX_VALUES, audit_anchor_change_controls

    parser = _add_anchor_change_controls_parser(argparse.ArgumentParser(prog="groupbench").add_subparsers())
    args = parser.parse_args(argv)

    def exact_values(path, key):
        doc = load_document(_read_input(path))
        if (type(doc) is not dict or set(doc) != {"schema_version", key}
                or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
                or type(doc[key]) is not list or not 1 <= len(doc[key]) <= MAX_VALUES):
            raise ValueError("invalid anchor document or population")
        return doc[key]

    try:
        rows = exact_values(args.readings, "rows")
        roster = exact_values(args.roster, "expected_blocks")
        if any(type(row) is not list or len(row) != 7 for row in rows):
            raise ValueError("anchor measurements require exactly seven fields")
        audit = audit_anchor_change_controls([tuple(row) for row in rows], expected_blocks=roster)
        values = asdict(audit)
        count = values.pop("n_blocks")
        report = {
            "schema_id": "mlcalc.anchor_change_controls_audit", "schema_version": 1,
            "claim_scope": "descriptive_supplied_blocks_only", "n_blocks": count,
            **{name: {metric: str(value) for metric, value in comparison.items()}
               for name, comparison in values.items()},
        }
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, InvalidOperation):
        print("anchor change controls audit rejected: invalid, unavailable or mismatched inputs",
              file=sys.stderr)
        return 2
    return 0


def _zip_payload_audit_main(argv):
    from zipfile import BadZipFile, LargeZipFile
    from zlib import error as CompressionError
    from .verification import audit_zip_payloads

    parser = argparse.ArgumentParser(prog="mlcalc audit-zip-payloads", allow_abbrev=False,
        description="Audit expected ZIP member payload presence without extraction.")
    parser.add_argument("archive", type=Path, help="Local single-volume ZIP archive")
    parser.add_argument("manifest", type=Path, help="Separately frozen expected relative paths and byte sizes")
    args = parser.parse_args(argv)
    try:
        report = audit_zip_payloads(args.archive, args.manifest)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError, BadZipFile, LargeZipFile, CompressionError,
            EOFError, RecursionError, RuntimeError):
        print("ZIP payload audit rejected: invalid, unsupported or mismatched inputs", file=sys.stderr)
        return 2
    return int(report["n_nonzero_files"] != report["n_expected_files"])


def _numeric_csv_audit_main(argv):
    from csv import Error as CsvError
    from decimal import InvalidOperation
    from .verification import audit_numeric_csv

    parser = argparse.ArgumentParser(prog="mlcalc audit-numeric-csv", allow_abbrev=False,
        description="Check frozen CSV shape and exact decimal columns; aggregate counts only.")
    parser.add_argument("csv", type=Path, help="Local UTF-8 CSV file")
    parser.add_argument("contract", type=Path, help="Frozen v1 ordered columns, numeric subset, and exact row count")
    parser.add_argument("--expected-row-roster", type=Path,
                        help="Separately frozen v1 exact string row keys")
    args = parser.parse_args(argv)
    try:
        report = audit_numeric_csv(args.csv, args.contract, expected_row_roster=args.expected_row_roster)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError, CsvError, InvalidOperation, RecursionError):
        print("numeric CSV audit rejected: invalid, unavailable or mismatched inputs", file=sys.stderr)
        return 2
    return 0


def _read_qualification_main(argv):
    from dataclasses import asdict
    import re
    from .budget_comparison import _read_input, _read_stdin, load_document
    from .elapsed_lag_support import _label
    from .quantity_contract import (
        _audit_read_qualification_against_contract,
        _read_qualification_contract,
    )

    parser = argparse.ArgumentParser(prog="mlcalc audit-read-qualification", allow_abbrev=False,
        description="Compare last-read and full-streak selection on a separately frozen episode roster.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("records", type=Path, nargs="?",
                        help="V1 JSON with value_unit and episodes: [ID, prior-read array, fresh follow-up]")
    source.add_argument("--stdin", action="store_true",
                        help="Read UTF-8 episode JSON from stdin (at most 8,000,000 bytes)")
    parser.add_argument("contract", type=Path,
                        help="Frozen v1 JSON with value_unit, expected_episodes, streak and closed band")
    parser.add_argument("--expected-contract-sha256", metavar="HEX", action=_ReportOptionOnce,
                        help="Independently frozen digest of the exact contract bytes (at most 8,000,000 bytes)")
    args = parser.parse_args(argv)

    def check(document, fields):
        if (type(document) is not dict or set(document) != fields | {"schema_version", "value_unit"}
                or type(document["schema_version"]) is not int or document["schema_version"] != 1):
            raise ValueError("Expected exact version-1 declarations")
        return _label(document["value_unit"])

    try:
        # Verify the separate local source exists and parses before consuming a pipe.
        expected = getattr(args, "expected_contract_sha256", None)
        if expected is None:
            contract_text = _read_input(args.contract)
        else:
            if re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
                raise ValueError("Expected SHA-256 must be 64 hexadecimal characters")
            # Compare and parse one bounded snapshot. A second path read could
            # validate one contract but use another.
            raw_contract = _read_input(args.contract, raw_bytes=True)
            if hashlib.sha256(raw_contract).hexdigest() != expected.lower():
                raise ValueError("Frozen contract byte digest mismatch")
            contract_text = raw_contract.decode("utf-8")
        contract = load_document(contract_text)
        contract_unit = check(contract, {"expected_episodes", "streak", "band"})
        frozen = _read_qualification_contract(
            contract["expected_episodes"], contract["streak"], contract["band"])
        records = load_document(_read_stdin() if args.stdin else _read_input(args.records))
        if check(records, {"episodes"}) != contract_unit:
            raise ValueError("Declared value units disagree")
        episodes = records["episodes"]
        if type(episodes) is not list or any(type(row) is not list or len(row) != 3 for row in episodes):
            raise ValueError("Expected an array of episode triples")
        result = asdict(_audit_read_qualification_against_contract(
            [tuple(row) for row in episodes], frozen))
        for key in ("roster_rate", "last_selected_rate", "streak_selected_rate"):
            value = result.pop(key)
            result[key + "_exact"] = None if value is None else str(value)
    except (ValueError, OSError, TypeError, OverflowError):
        print("read qualification audit rejected: invalid, unavailable or mismatched inputs", file=sys.stderr)
        return 2
    print(json.dumps({
        "schema_id": "mlcalc.read_qualification_audit", "schema_version": 1,
        "claim_scope": "descriptive_supplied_episodes_only",
        "band_rule": "closed", "chronology_verified": False, "identical_exposure_verified": False,
        **result,
    }, sort_keys=True, allow_nan=False))
    return 0


def _inspect_package_source_main(argv):
    from .package_source import observe_package_source

    parser = argparse.ArgumentParser(prog="mlcalc inspect-package-source", allow_abbrev=False,
        description="Report the fixed GroupBench Python source fingerprint. No models or caller paths; not proof of executed code.")
    parser.parse_args(argv)
    result = observe_package_source()
    available = result["status"] == "available"
    report = {
        "schema_id": "mlcalc.package_source_inspection", "schema_version": 1,
        "status": result["status"], "source_scope": result["scope"], "source_algorithm": result["algorithm"],
        "source_sha256": result["sha256"] if available else None,
        "n_source_files": len(result["files"]) if available else None,
        "executed_code_verified": False,
    }
    if not available:
        report["reason"] = result["reason"]
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if available else 2


def _pairing_envelope_main(argv):
    from .budget_comparison import _read_input, load_document
    from .quantity_contract import _PAIRING_MAX_BINS, PairingCertificate, certify_pairing_envelope

    parser = argparse.ArgumentParser(prog="mlcalc certify-pairing-envelope", allow_abbrev=False,
        description="Verify exact minimum and maximum costs over all couplings of supplied integer histograms.")
    parser.add_argument("document", type=Path,
                        help="V1 JSON: origin_counts, endpoint_counts, costs, minimum and maximum certificates")
    args = parser.parse_args(argv)

    def vector(value):
        if type(value) is not list or not 1 <= len(value) <= _PAIRING_MAX_BINS:
            raise ValueError("Expected a bounded JSON array")
        return tuple(value)

    def matrix(value):
        return tuple(vector(row) for row in vector(value))

    def certificate(value):
        if type(value) is not dict or set(value) != {"flow", "origin_potential", "endpoint_potential"}:
            raise ValueError("Expected one flow and both potential arrays")
        return PairingCertificate(matrix(value["flow"]), vector(value["origin_potential"]),
                                  vector(value["endpoint_potential"]))

    try:
        doc = load_document(_read_input(args.document))
        if (type(doc) is not dict
                or set(doc) != {"schema_version", "origin_counts", "endpoint_counts", "costs", "minimum", "maximum"}
                or type(doc["schema_version"]) is not int or doc["schema_version"] != 1):
            raise ValueError("Expected a version-1 pairing certificate document")
        result = certify_pairing_envelope(vector(doc["origin_counts"]), vector(doc["endpoint_counts"]),
                                          matrix(doc["costs"]), certificate(doc["minimum"]),
                                          certificate(doc["maximum"]))
    except (ValueError, TypeError, OSError):
        print("pairing envelope rejected: invalid local document or inconsistent pairing certificates",
              file=sys.stderr)
        return 2
    print(json.dumps({"schema_id": "mlcalc.pairing_envelope_certificate", "schema_version": 1,
                      "pair_count": result.pair_count, "minimum_exact": str(result.minimum),
                      "maximum_exact": str(result.maximum),
                      "claim_scope": "supplied_histogram_cost_couplings_only",
                      "measured_pairing_verified": False}, sort_keys=True, allow_nan=False))
    return 0


def _validate_feature_manifest_main(argv):
    parser = argparse.ArgumentParser(prog="mlcalc validate-feature-manifest", allow_abbrev=False,
        description="Check the standalone version-1 feature declaration without reading a training table.")
    parser.add_argument("manifest", type=Path, help="Local feature_schema.json")
    args = parser.parse_args(argv)
    _load_dependencies("read_feature_manifest")
    try:
        features = read_feature_manifest(args.manifest)
    except (ValueError, TypeError, OSError):
        print("feature manifest rejected: unavailable local file or invalid version-1 feature declaration.",
              file=sys.stderr)
        return 2
    print(json.dumps({"schema_id": "mlcalc.feature_manifest_preflight", "schema_version": 1,
                      "feature_manifest_version": 1, "n_features": len(features),
                      "claim_scope": "declaration_only", "training_columns_verified": False},
                     sort_keys=True, allow_nan=False))
    return 0


def _validate_prediction_main(run_dir):
    # The prediction schema reader uses only the standard library; keep this
    # route outside the model-dependency and pandas-specific error boundary.
    _load_dependencies("validate_prediction_bundle_schema")
    try:
        result = validate_prediction_bundle_schema(run_dir)
        print(f"Prediction contract {result.contract_version} checked: schema {result.schema_version}, {result.n_predictions} rows, {result.n_features} features.")
        print(f"Input support: {result.input_support}.")
        print("Checked metadata subset and exact CSV bytes only; not scientific correctness, authenticity, model execution, or an atomic snapshot.")
        if result.schema_version == "1.5":
            print("Declared candidate, selection and weighted-fit details are consistency-checked, not proof of actual training weights or source truth.")
        print("Additional manifest fields and unlisted files are not validated.")
        return 0
    except (ValueError, TypeError, OSError) as exc:
        print(f"groupbench: {exc}", file=sys.stderr)
        return 2


def _leaderboard_float(value):
    # Preserve nonzero scores below the fixed-decimal display resolution.
    return f"{value:.4e}" if 0 < abs(value) < 0.0001 else f"{value:.4f}"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "audit-read-qualification":
        return _read_qualification_main(argv[1:])
    if argv and argv[0] == "inspect-package-source":
        return _inspect_package_source_main(argv[1:])
    if argv and argv[0] == "certify-pairing-envelope":
        return _pairing_envelope_main(argv[1:])
    if argv and argv[0] == "validate-feature-manifest":
        return _validate_feature_manifest_main(argv[1:])
    if argv and argv[0] == "verify":
        return _verify_main(argv[1:])
    if argv and argv[0] == "plan-group-forward-windows":
        from .group_time_json import main as plan_group_windows
        return plan_group_windows(argv[1:])
    if argv and argv[0] == "validate-group-forward-bundle":
        return _validate_group_forward_main(argv[1:])
    if argv and argv[0] == "audit-numeric-csv":
        return _numeric_csv_audit_main(argv[1:])
    if argv and argv[0] == "audit-zip-payloads":
        return _zip_payload_audit_main(argv[1:])
    if argv and argv[0] == "audit-schedule-gaps":
        from .elapsed_lag_support import schedule_gap_main
        return schedule_gap_main(argv[1:])
    if argv and argv[0] == "audit-physical-block-weights":
        from .elapsed_lag_support import physical_block_weights_main
        return physical_block_weights_main(argv[1:])
    if argv and argv[0] == "compare-release-count-shared-offset":
        from .elapsed_lag_support import release_count_shared_offset_main
        return release_count_shared_offset_main(argv[1:])
    if argv and argv[0] == "compare-control-availability":
        from .elapsed_lag_support import control_availability_main
        return control_availability_main(argv[1:])
    if argv and argv[0] == "compare-elapsed-lag-support":
        from .elapsed_lag_support import main as compare_elapsed_lags
        return compare_elapsed_lags(argv[1:])
    if argv and argv[0] == "audit-anchor-change-controls":
        return _audit_anchor_change_controls_main(argv[1:])
    if argv and argv[0] == "audit-affine-readouts":
        return _audit_affine_readouts_main(argv[1:])
    if argv and argv[0] == "audit-polarity-mirror":
        return _audit_polarity_mirror_main(argv[1:])
    if argv and argv[0] == "compare-budgets":
        from .budget_comparison import main as compare_budgets
        return compare_budgets(argv[1:], prog="mlcalc compare-budgets")
    if argv and argv[0] == "compare-intervals":
        return _compare_intervals_main(argv[1:])
    if argv and argv[0] == "compare-predictions":
        from .saved_scoring import compare_main
        return compare_main(argv[1:])
    if argv and argv[0] == "evaluate-binary":
        # Reuse the strict saved-document parser and stdout-only evaluator.
        from .binary.saved_evaluation import main as evaluate_binary
        return evaluate_binary(argv[1:])
    if argv and argv[0] == "score-predictions":
        from .saved_scoring import main as score_predictions
        return score_predictions(argv[1:])
    if argv and argv[0] == "evaluate-intervals":
        # Keep one parser and evaluator for both entry points, including errors.
        from .interval_evaluation import main as evaluate_intervals
        return evaluate_intervals(argv[1:])
    parser = argparse.ArgumentParser(
        prog="groupbench",
        description=("ML Super Calculator: grouped regression for local tables.\n"
                     "For numeric 0/1 classification, use the explicit binary namespace."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Start with a synthetic example:
  mlcalc demo --out runs/first-demo
  This fits models and writes files. Choose a new output directory.
  Open runs/first-demo/report.html in your browser to read the offline report.
  Synthetic results do not establish performance on real materials.

Working with your own data:
  mlcalc plan-group-forward-windows --help  Plan declared whole-group time windows; stdout JSON, zero fits.
  mlcalc validate-group-forward-bundle --help  Check a saved temporal bundle without refitting.
  mlcalc plan run --help     See how to preview fit counts without fitting.
  mlcalc run --help          Evaluate a local regression CSV.
  mlcalc predict --help      Fit on training data and predict new rows.
  mlcalc binary --help       Use the separate numeric 0/1 workflow.
  mlcalc evaluate-binary --help  Score a complete saved binary probability cohort; no fitting.
  mlcalc evaluate-intervals --help  Score saved bounds or report an opt-in coverage diagnostic.
  mlcalc compare-intervals --help  Compute matched candidate-minus-reference interval scores.
  mlcalc compare-budgets --help  Compare two methods at two saved validation budgets.
  mlcalc compare-elapsed-lag-support --help  Compare exact within-group elapsed lag distributions.
  mlcalc compare-control-availability --help  Compare fixed versus updated control availability.
  mlcalc audit-schedule-gaps --help  Count adjacent gaps beyond a frozen maximum.
  mlcalc audit-polarity-mirror --help  Check matched +V/-V electrical readings against a frozen roster.
  mlcalc audit-affine-readouts --help  Compare two readout paths with a reserved interior standard.
  mlcalc audit-anchor-change-controls --help  Audit anchor changes against matched sham and reference paths.
  mlcalc compare-predictions --help  Compare two saved regression bundles on identical query bytes; no fitting.
  mlcalc score-predictions --help  Join complete later outcomes to saved regression predictions; no fitting.

Use mlcalc <command> --help for required inputs and options.
The groupbench command is an alias for the same CLI.""",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan-group-forward-windows", add_help=False,
                   help="Plan declared whole-group forward windows; strict metadata JSON, stdout JSON, zero fits")
    sub.add_parser("audit-read-qualification", add_help=False,
                   help="Compare last-read and full-streak qualification on a frozen episode roster")
    sub.add_parser("inspect-package-source", add_help=False,
                   help="Observe a fingerprint of the fixed GroupBench Python source inventory")
    sub.add_parser("certify-pairing-envelope", add_help=False,
                   help="Verify exact cost extrema over couplings of supplied histograms")
    sub.add_parser("validate-feature-manifest", add_help=False,
                   help="Preflight a standalone feature declaration without reading training data")
    sub.add_parser("audit-numeric-csv", add_help=False,
                   help="Check frozen CSV row count, ordered header, and exact decimal fields")
    sub.add_parser("audit-zip-payloads", add_help=False,
                   help="Audit exact ZIP inventory and absent, empty or all-NUL payloads without extraction")
    sub.add_parser("audit-schedule-gaps", add_help=False,
                   help="Audit adjacent schedule gaps against a frozen roster and maximum")
    sub.add_parser("audit-physical-block-weights", add_help=False,
                   help="Audit fixed target mass concentration on a frozen physical-block roster")
    sub.add_parser("compare-release-count-shared-offset", add_help=False,
                   help="Bound timely release count differences under one common clock offset")
    sub.add_parser("compare-control-availability", add_help=False,
                   help="Compare two declared information cutoffs on the same frozen control roster")
    sub.add_parser("compare-elapsed-lag-support", add_help=False,
                   help="Compare exact unordered elapsed-lag multiplicities on a frozen group roster")
    sub.add_parser("compare-budgets", add_help=False,
                   help="Compare two methods at two saved budgets; stdout JSON, no fitting")
    sub.add_parser("compare-predictions", add_help=False,
                   help="Compare saved regression predictions on a complete common query cohort; stdout JSON, no fitting")
    sub.add_parser("evaluate-binary", add_help=False,
                   help="Score saved binary probabilities; strict JSON input, stdout JSON, no fitting")
    sub.add_parser("score-predictions", add_help=False,
                   help="Score saved regression predictions against complete later outcomes; stdout JSON, no fitting")
    sub.add_parser("evaluate-intervals", add_help=False,
                   help="Score saved interval coverage, width and interval score; no fitting or calibration")
    # A partial switch such as --over must never authorize replacing files.
    # Keep execution and its no-fit preview on the same exact-option contract.
    demo = sub.add_parser("demo", allow_abbrev=False, help="Evaluate the wholly synthetic materials-process fixture")
    _add_protocol(demo)
    demo.add_argument("--groups", type=int, default=24)
    demo.add_argument("--rows-per-group", type=int, default=12)
    run = sub.add_parser("run", allow_abbrev=False, help="Evaluate a local CSV; target and group are never features")
    run.add_argument("csv_path", type=Path)
    _add_columns(run)
    _add_protocol(run, domain_selection=True)
    predict = sub.add_parser("predict", allow_abbrev=False, help="Fit a local model on training CSV and predict feature-only new CSV")
    predict.add_argument("csv_path", type=Path, help="Labeled training CSV")
    predict.add_argument("new_csv_path", type=Path, help="New rows: exactly the feature columns")
    _add_columns(predict)
    _add_protocol(predict, outer=False, domain_selection=True)
    plan = sub.add_parser("plan", help="Validate inputs and preview exact split/fit counts without fitting or writing",
                          description="Print a JSON execution plan to stdout only. No models, predictions or result files are created.")
    plan_sub = plan.add_subparsers(dest="plan_mode", required=True)
    for mode in ("run", "predict"):
        preview = plan_sub.add_parser(mode, help=f"Preview {mode} without fitting or writing", allow_abbrev=False)
        preview.add_argument("csv_path", type=Path, help="Labeled training CSV")
        if mode == "predict":
            preview.add_argument("new_csv_path", type=Path, help="New rows: exactly the feature columns")
        _add_columns(preview)
        _add_protocol(preview, outer=mode == "run", output=False, domain_selection=True)
    _add_verify_parser(sub)
    _add_polarity_mirror_parser(sub)
    _add_affine_readouts_parser(sub)
    _add_anchor_change_controls_parser(sub)
    _add_compare_intervals_parser(sub)
    _add_group_forward_validate_parser(sub)
    schema = sub.add_parser("validate-prediction-bundle", allow_abbrev=False,
                            help="Check supported regression prediction metadata and CSV consistency",
                            description="Read-only checksum and bounded structural consistency, not scientific/model validation.",
                            epilog="POSIX only. Limits: 16 KiB checksums, 1 MiB manifest, 4 MiB CSV. Exit 0 checked, 2 failed.")
    schema.add_argument("run_dir", type=Path)
    evaluation_schema = sub.add_parser("validate-evaluation-bundle", allow_abbrev=False, help="Check saved regression evaluation rows, folds and metrics without fitting")
    evaluation_schema.add_argument("run_dir", type=Path)
    evaluation_schema.add_argument("--require-run-key", action="store_true",
                                   help="Require a consistent declared data/config run key in every schema")
    evaluation_schema.add_argument("--expected-checksums-sha256", metavar="HEX", action=_ReportOptionOnce,
                                   help="Require checksums.json to match an independently recorded SHA-256")
    fixture = sub.add_parser("fixture", allow_abbrev=False, help="Write a wholly synthetic materials-process CSV")
    destination = fixture.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="Create a new CSV file; never overwrite an existing path")
    destination.add_argument("--stdout", action="store_true", help="Write only the synthetic UTF-8 CSV to stdout")
    fixture.add_argument("--groups", type=int, default=24)
    fixture.add_argument("--rows-per-group", type=int, default=12)
    fixture.add_argument("--seed", type=int, default=7)
    from .binary.cli import add_binary_parser, run_binary
    add_binary_parser(sub)
    args = parser.parse_args(argv)
    if args.command == "validate-prediction-bundle":
        return _validate_prediction_main(args.run_dir)
    try:
        _load_dependencies(*_DEPENDENCIES)
    except ImportError:
        # Report the environment boundary without leaking import paths or
        # doing any work. The pandas error handler below requires pandas.
        print("error: the tabular calculator or its existing ML dependencies are unavailable; "
              "check the current Python environment and complete distribution. "
              "Use `mlcalc --help` for dependency-free command navigation.", file=sys.stderr)
        return 2
    try:
        if args.command == "binary":
            return run_binary(args)
        if args.command == "validate-evaluation-bundle":
            options = {}
            if args.require_run_key:
                options["require_run_key"] = True
            expected = getattr(args, "expected_checksums_sha256", None)
            if expected is not None:
                options["expected_checksums_sha256"] = expected
            result = validate_evaluation_bundle(args.run_dir, **options)
            print(f"Evaluation contract {result.contract_version} checked: schema {result.schema_version}, {result.n_rows} rows, {result.n_groups} groups, {result.n_models} models.")
            if expected is not None:
                print("Checksum manifest matches the independently supplied SHA-256.")
            print("Saved regression metric consistency only; not scientific validity, source authenticity, model execution or an atomic snapshot.")
            if result.schema_version == "1.4":
                print("Declared inner selection and weighted-fit details are consistency-checked, not proof of actual training weights or source truth.")
                print("Features, other metadata and unlisted files are not validated.")
            elif result.schema_version in ("1.0", "1.1"):
                print("When retained, candidate identities and winners are checked against the declared scores; inner scores are not recomputed.")
                print("Features, other metadata and unlisted files are not validated.")
            else:
                print("Inner selection, features, other metadata and unlisted files are not validated.")
            return 0
        if args.command == "fixture":
            frame = make_materials_fixture(args.groups, args.rows_per_group, args.seed)
            if args.stdout:
                # Match the UTF-8 file route without the terminal's locale or
                # text newline translation. Keep text-only injected streams
                # (such as redirect_stdout in library usage) usable too.
                raw = getattr(sys.stdout, "buffer", None)
                destination = codecs.getwriter("utf-8")(raw) if raw is not None else sys.stdout
                frame.to_csv(destination, index=False)
                destination.flush()
                return 0
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8", newline="") as handle:
                frame.to_csv(handle, index=False)
            print(f"Synthetic fixture written to {args.out}")
            return 0
        # Resolve only regression tabular options; demo and binary stay unchanged.
        domain_options = {}
        if args.command in ("run", "predict", "plan"):
            if args.inner_strategy == DOMAIN:
                if args.inner_splits is not None:
                    raise ValueError("--inner-splits cannot be supplied with leave_one_domain_out; "
                                     "omit it because folds are derived from training domains.")
                if args.domain is None:
                    raise ValueError("leave_one_domain_out requires --domain.")
            else:
                if args.domain is not None:
                    raise ValueError("--domain requires --inner-strategy leave_one_domain_out.")
                if args.inner_splits is None:
                    args.inner_splits = 3
            domain_options = dict(inner_strategy=args.inner_strategy, domain=args.domain)
        source_hash = None
        overwrite = getattr(args, "overwrite", False)
        if args.command in ("demo", "run", "predict"):
            _check_output_directory(args.out)
            if overwrite:
                from .report import check_overwrite_artifact_paths
                check_overwrite_artifact_paths(args.out, OUTPUT_NAMES)
        if args.command == "predict":
            ensure_prediction_output(args.out)
        if args.command in ("run", "predict"):
            sources = [args.csv_path] + ([args.new_csv_path] if args.command == "predict" else [])
            if args.features_file is not None:
                sources.append(args.features_file)
            protect_input_files(sources, args.out)
        if args.command != "plan" and not overwrite and any((args.out / name).exists() or (args.out / name).is_symlink() for name in OUTPUT_NAMES):
            raise FileExistsError("Output already contains a report; choose a new --out or use --overwrite.")
        if args.command == "demo":
            frame = make_materials_fixture(args.groups, args.rows_per_group, args.seed)
            target, group, features = "response", "batch", None
        else:
            frame, features, source_hash = _read_training(args)
            target, group = args.target, args.group
        options = dict(target=target, group=group, features=features,
                       inner_splits=args.inner_splits, random_state=args.seed,
                       baselines=tuple(x.strip() for x in args.baselines.split(",")),
                       objective=args.objective, source_sha256=source_hash, categorical_encoding=args.categorical_encoding,
                       **domain_options)
        if args.command == "plan":
            if args.plan_mode == "predict":
                incoming, prediction_source_hash = _read_csv_with_hash(args.new_csv_path)
                result = plan_prediction(frame, incoming, **options, prediction_source_sha256=prediction_source_hash)
            else:
                result = plan_benchmark(frame, **options, outer_splits=args.outer_splits)
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "predict":
            incoming, prediction_source_hash = _read_csv_with_hash(args.new_csv_path)
            result = fit_predict(frame, incoming, **options, prediction_source_sha256=prediction_source_hash)
            destination = result.write(args.out, overwrite=overwrite)
            print(f"Predictions: {destination}\nInner-selected candidate: {result.manifest['selected_candidate']}")
            print("Full-data refit predictions, not held-out evaluation. Use `run` to evaluate generalization first.")
        else:
            result = benchmark(frame, **options, outer_splits=args.outer_splits)
            report = result.write(args.out, overwrite=overwrite)
            from .report import _format_r2
            print(result.leaderboard[["model", "group_mae", "mae", "rmse", "r2"]].to_string(
                index=False, float_format=_leaderboard_float,
                formatters={"r2": lambda value: _format_r2(value, _leaderboard_float)}))
            print(f"\nOffline report: {report}\nRun key: {result.manifest['run_key']}")
            print("Selection uses only inner folds. Review outputs for sensitive values before sharing.")
        return 0
    except (ValueError, TypeError, OSError, pd.errors.ParserError) as exc:
        print(f"groupbench: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
