#!/usr/bin/env python3
"""Reconcile independently pinned digest and device declarations before splitting.

Each manifest must declare the identical (split, trace_id) roster. A declared
digest assigned to several namespaced device keys is flagged even within one
split. An optional independently pinned split,trace_id roster can detect
rows omitted by both declarations. With --bind-expected-roster, use
split,trace_id,trace_sha256,device_namespace,device_id instead to detect
digest or device-key drift on the same split/trace. Matching declarations
do not verify raw bytes or physical identities, or detect omissions upstream
of the plan. An optional separately pinned device_namespace,device_id,
isolation_group_id CSV must cover exactly the observed device keys. It
detects aliases or clustered devices assigned across splits under a declared
isolation group, not previously unrecognized physical relationships.
Optionally pin a complete split,trace_id,operation,artifact_sha256 ledger
and specify the permitted fit split. FIT records input membership, APPLY
records artifact consumption, NONE explicitly declares neither (empty
artifact field). An artifact can be applied on held rows after train-only
fit. Optionally pin a separate split,trace_id,artifact_sha256,trace_sha256
plan for exact FIT membership and source digest binding. This requires
digest identities already frozen independently of the ledger.
It does not attest actual execution, source bytes, or artifact bytes.
"""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_ancestry as ancestry
    from . import audit_trace_split_devices as devices
    from . import audit_trace_split_digests as digests
else:
    import audit_trace_split_ancestry as ancestry
    import audit_trace_split_devices as devices
    import audit_trace_split_digests as digests


def _validated_rows(raw):
    # Only called after the corresponding auditor has verified the same bytes.
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    next(reader)
    return reader


_BOUND_ROSTER_HEADER = [*ancestry.SPLIT_HEADER, "trace_sha256", "device_namespace", "device_id"]


def _expected_roster(raw, pin, *, bind):
    expected, seen = {}, set()
    header = _BOUND_ROSTER_HEADER if bind else ancestry.SPLIT_HEADER
    for split, trace, *binding in ancestry._rows(raw, pin, header, digests.MAX_ROWS):
        if not digests.SPLIT.fullmatch(split) or not digests.valid_key(trace) or trace in seen:
            raise ValueError("invalid expected split/key or trace assigned more than once")
        if bind:
            digest, namespace, device = binding
            if (not digests.HEX.fullmatch(digest) or not digests.valid_key(namespace)
                    or not digests.valid_key(device)):
                raise ValueError("invalid expected trace digest or device key")
        seen.add(trace)
        expected[(split, trace)] = tuple(binding)
    if len({split for split, _ in expected}) < 2:
        raise ValueError("expected roster must declare at least two nonempty splits")
    return expected


_GROUP_HEADER = ["device_namespace", "device_id", "isolation_group_id"]


def _audit_isolation_groups(device_at, raw, pin):
    declared = {}
    for namespace, device, group in ancestry._rows(raw, pin, _GROUP_HEADER, digests.MAX_ROWS):
        key = (namespace, device)
        if not all(map(digests.valid_key, (namespace, device, group))) or key in declared:
            raise ValueError("invalid isolation group key or device key mapped more than once")
        declared[key] = group
    observed = set(device_at.values())
    missing = observed - declared.keys()
    unexpected = declared.keys() - observed

    def records(keys):
        return [{"device_namespace": namespace, "device_id": device}
                for namespace, device in sorted(keys)]

    group_splits = defaultdict(lambda: defaultdict(list))
    for (split, trace), key in device_at.items():
        if key in declared:
            group_splits[declared[key]][split].append(trace)
    conflicts = [
        {"isolation_group_id": group,
         "trace_ids_by_split": {split: sorted(ids) for split, ids in sorted(per_split.items())}}
        for group, per_split in sorted(group_splits.items()) if len(per_split) > 1
    ]
    return {
        "isolation_group_manifest_sha256": pin,
        "isolation_group_keys_complete": not (missing or unexpected),
        "isolation_group_missing_device_keys": records(missing),
        "isolation_group_unexpected_device_keys": records(unexpected),
        "cross_split_declared_isolation_groups": conflicts,
    }


_FIT_HEADER = [*ancestry.SPLIT_HEADER, "operation", "artifact_sha256"]
_FIT_PLAN_HEADER = [*ancestry.SPLIT_HEADER, "artifact_sha256", "trace_sha256"]


def _compare_fit_source_plan(observed, digest_at, fit_split, raw, pin):
    expected = {}
    for split, trace, artifact, source in ancestry._rows(
            raw, pin, _FIT_PLAN_HEADER, 2 * digests.MAX_ROWS):
        key = (split, trace, artifact)
        if (split != fit_split or not digests.valid_key(trace)
                or not digests.HEX.fullmatch(artifact) or not digests.HEX.fullmatch(source)
                or key in expected):
            raise ValueError("invalid or duplicate frozen fit source row")
        expected[key] = source
    if not expected:
        raise ValueError("fit source plan requires at least one FIT row")

    def records(keys):
        return [{"split": split, "trace_id": trace, "artifact_sha256": artifact}
                for split, trace, artifact in sorted(keys)]

    missing = records(expected.keys() - observed)
    extra = records(observed - expected.keys())
    drift = records(key for key in expected.keys() & observed
                    if digest_at.get(key[:2]) != expected[key])
    return {"fit_source_plan_sha256": pin, "fit_source_plan_missing_rows": missing,
            "fit_source_plan_unexpected_rows": extra,
            "fit_source_plan_trace_digest_mismatches": drift,
            "fit_source_plan_matches": not (missing or extra or drift)}


def _audit_fit_sources(digest_at, fit_split, raw, pin, *, plan_raw=None, plan_pin=None):
    roster = digest_at.keys()
    if not isinstance(fit_split, str) or fit_split not in {s for s, _ in roster}:
        raise ValueError("fit split must identify an observed split")
    by_trace = defaultdict(set)
    by_fit, by_apply = defaultdict(set), defaultdict(set)
    for split, trace, operation, artifact in ancestry._rows(
            raw, pin, _FIT_HEADER, 2 * digests.MAX_ROWS):
        key = split, trace
        if not digests.SPLIT.fullmatch(split) or not digests.valid_key(trace):
            raise ValueError("invalid fit ledger split/trace key")
        if operation == "NONE":
            if artifact or by_trace[key]:
                raise ValueError("NONE requires an empty artifact and cannot mix with other rows")
        elif operation not in {"FIT", "APPLY"} or not digests.HEX.fullmatch(artifact):
            raise ValueError("expected FIT/APPLY with a lowercase SHA-256 artifact key")
        elif ("NONE", "") in by_trace[key]:
            raise ValueError("NONE cannot mix with FIT/APPLY")
        if (operation, artifact) in by_trace[key]:
            raise ValueError("duplicate fitted artifact ledger row")
        by_trace[key].add((operation, artifact))
        if operation == "FIT":
            by_fit[artifact].add(key)
        elif operation == "APPLY":
            by_apply[artifact].add(key)

    def record(keys):
        return [{"split": split, "trace_id": trace} for split, trace in sorted(keys)]

    missing = roster - by_trace.keys()
    extra = by_trace.keys() - roster
    outside = [{"artifact_sha256": artifact, "rows": record(wrong)}
               for artifact, sources in sorted(by_fit.items())
               if (wrong := {key for key in sources if key[0] != fit_split})]
    no_fit = [{"artifact_sha256": artifact, "applied_rows": record(by_apply[artifact])}
              for artifact in sorted(by_apply.keys() - by_fit.keys())]
    report = {"fitted_artifact_ledger_sha256": pin, "permitted_fit_split": fit_split,
            "fitted_artifact_missing_trace_rows": record(missing),
            "fitted_artifact_unexpected_trace_rows": record(extra),
            "fitted_artifacts_with_sources_outside_fit_split": outside,
            "applied_artifacts_without_declared_fit_sources": no_fit,
            "declared_fitted_artifact_sources_valid": not (missing or extra or outside or no_fit)}
    if plan_raw is not None:
        observed = {(split, trace, artifact) for artifact, sources in by_fit.items()
                    for split, trace in sources}
        report.update(_compare_fit_source_plan(observed, digest_at, fit_split, plan_raw, plan_pin))
        report["declared_fitted_artifact_sources_valid"] &= report["fit_source_plan_matches"]
    return report


def audit(digest_raw, digest_pin, device_raw, device_pin, *, roster_raw=None, roster_pin=None,
          bind_roster=False, groups_raw=None, groups_pin=None,
          fit_raw=None, fit_pin=None, fit_split=None, fit_plan_raw=None, fit_plan_pin=None):
    if not (fit_raw is None and fit_pin is None and fit_split is None
            or fit_raw is not None and fit_pin is not None and fit_split is not None):
        raise ValueError("fitted artifact ledger bytes, SHA-256, and fit split are required together")
    if (fit_plan_raw is None) != (fit_plan_pin is None) or (fit_plan_raw is not None and fit_raw is None):
        raise ValueError("fit source plan bytes and SHA-256 require a fitted artifact ledger")
    if (groups_raw is None) != (groups_pin is None):
        raise ValueError("isolation group bytes and SHA-256 must be provided together")
    if (roster_raw is None) != (roster_pin is None):
        raise ValueError("expected roster bytes and SHA-256 must be provided together")
    if bind_roster and roster_raw is None:
        raise ValueError("binding mode requires an independently pinned expected roster")
    digest_report = digests.audit(digest_raw, digest_pin)
    device_report = devices.audit(device_raw, device_pin)
    digest_at = {(split, trace): digest
                 for split, trace, digest in _validated_rows(digest_raw)}
    device_at = {(split, trace): (namespace, device)
                 for split, trace, namespace, device in _validated_rows(device_raw)}
    if digest_at.keys() != device_at.keys():
        n_digest_only = len(digest_at.keys() - device_at.keys())
        n_device_only = len(device_at.keys() - digest_at.keys())
        raise ValueError(f"manifest (split, trace_id) rosters disagree: "
                         f"{n_digest_only} digest-only and {n_device_only} device-only rows")

    by_digest = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (split, trace), digest in digest_at.items():
        by_digest[digest][device_at[(split, trace)]][split].append(trace)
    aliases = []
    for digest, by_device in sorted(by_digest.items()):
        if len(by_device) < 2:
            continue
        splits = {split for by_split in by_device.values() for split in by_split}
        aliases.append({
            "trace_sha256": digest,
            "different_device_keys_cross_splits": len(splits) > 1,
            "declared_devices": [
                {"device_namespace": namespace, "device_id": device,
                 "trace_ids_by_split": {split: sorted(ids) for split, ids in sorted(per_split.items())}}
                for (namespace, device), per_split in sorted(by_device.items())
            ],
        })
    report = {
        "scope": "PINNED_JOINED_DECLARATIONS_NOT_VERIFIED_TRACE_BYTES_OR_PHYSICAL_PROVENANCE",
        "digest_manifest_sha256": digest_report["manifest_sha256"],
        "device_manifest_sha256": device_report["manifest_sha256"],
        "matched_trace_rows_by_split": digest_report["trace_rows_by_split"],
        "cross_split_digest_group_count": digest_report["cross_split_digest_group_count"],
        "cross_split_device_key_count": device_report["cross_split_device_key_count"],
        "digest_groups_with_multiple_declared_device_keys": aliases,
        "cross_split_digest_groups_with_different_device_keys": sum(
            group["different_device_keys_cross_splits"] for group in aliases),
        "no_declared_conflicts": (digest_report["declared_digests_disjoint_across_splits"]
                                  and device_report["declared_device_keys_disjoint_across_splits"]
                                  and not aliases),
    }
    if roster_raw is not None:
        expected = _expected_roster(roster_raw, roster_pin, bind=bind_roster)
        missing = expected.keys() - digest_at.keys()
        unexpected = digest_at.keys() - expected.keys()

        def records(keys):
            return [{"split": split, "trace_id": trace} for split, trace in sorted(keys)]

        report.update(expected_roster_sha256=roster_pin,
                      expected_trace_count=len(expected),
                      expected_roster_complete=not (missing or unexpected),
                      missing_expected_trace_rows=records(missing),
                      unexpected_trace_rows=records(unexpected))
        report["no_declared_conflicts"] &= report["expected_roster_complete"]
        if bind_roster:
            mismatches = []
            for key in sorted(expected.keys() & digest_at.keys()):
                split, trace = key
                digest, namespace, device = expected[key]
                wrong_digest = digest_at[key] != digest
                wrong_device = device_at[key] != (namespace, device)
                if wrong_digest or wrong_device:
                    mismatches.append({"split": split, "trace_id": trace,
                                       "trace_sha256_mismatch": wrong_digest,
                                       "device_key_mismatch": wrong_device})
            report["expected_roster_bindings_match"] = report["expected_roster_complete"] and not mismatches
            report["expected_roster_binding_mismatches"] = mismatches
            report["no_declared_conflicts"] &= report["expected_roster_bindings_match"]
    if groups_raw is not None:
        checks = _audit_isolation_groups(device_at, groups_raw, groups_pin)
        report.update(checks)
        report["no_declared_conflicts"] &= (checks["isolation_group_keys_complete"]
                                            and not checks["cross_split_declared_isolation_groups"])
    if fit_raw is not None:
        checks = _audit_fit_sources(digest_at, fit_split, fit_raw, fit_pin,
                                    plan_raw=fit_plan_raw, plan_pin=fit_plan_pin)
        report.update(checks)
        report["no_declared_conflicts"] &= checks["declared_fitted_artifact_sources_valid"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digests", type=Path, required=True)
    parser.add_argument("--digests-sha256", required=True)
    parser.add_argument("--devices", type=Path, required=True)
    parser.add_argument("--devices-sha256", required=True)
    parser.add_argument("--expected-roster", type=Path)
    parser.add_argument("--expected-roster-sha256")
    parser.add_argument("--bind-expected-roster", action="store_true",
                        help="require a five-column roster binding each trace to its digest and device key")
    parser.add_argument("--isolation-groups", type=Path,
                        help="require complete independently mapped device isolation groups")
    parser.add_argument("--isolation-groups-sha256")
    parser.add_argument("--fitted-artifacts", type=Path)
    parser.add_argument("--fitted-artifacts-sha256")
    parser.add_argument("--fit-split", help="only this split may contribute to declared fitting")
    parser.add_argument("--fit-source-plan", type=Path,
                        help="independently frozen FIT artifact/trace membership with source digests")
    parser.add_argument("--fit-source-plan-sha256")
    args = parser.parse_args(argv)
    try:
        if (args.expected_roster is None) != (args.expected_roster_sha256 is None):
            raise ValueError("expected roster and SHA-256 must be provided together")
        if (args.isolation_groups is None) != (args.isolation_groups_sha256 is None):
            raise ValueError("isolation group file and SHA-256 must be provided together")
        roster = None if args.expected_roster is None else digests.read_bounded(args.expected_roster)
        groups = None if args.isolation_groups is None else digests.read_bounded(args.isolation_groups)
        fit_raw = (None if args.fitted_artifacts is None
                   else digests.read_bounded(args.fitted_artifacts))
        plan_raw = (None if args.fit_source_plan is None
                    else digests.read_bounded(args.fit_source_plan))
        report = audit(digests.read_bounded(args.digests), args.digests_sha256,
                       digests.read_bounded(args.devices), args.devices_sha256,
                       roster_raw=roster, roster_pin=args.expected_roster_sha256,
                       bind_roster=args.bind_expected_roster, groups_raw=groups,
                       groups_pin=args.isolation_groups_sha256,
                       fit_raw=fit_raw, fit_pin=args.fitted_artifacts_sha256, fit_split=args.fit_split,
                       fit_plan_raw=plan_raw, fit_plan_pin=args.fit_source_plan_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split provenance audit unavailable: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["no_declared_conflicts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
