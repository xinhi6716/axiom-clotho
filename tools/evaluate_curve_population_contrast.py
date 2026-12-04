#!/usr/bin/env python3
"""Aggregate complete paired curve scores for two different population targets.

Plan: {primary, min_common_fraction, branches, devices: {device: wafer}}.
Primary is "EQUAL_DEVICE" or "EQUAL_WAFER". IDs are canonical, not physical
identity evidence. Receipt: {devices: {device: evaluate_masked_curve_integral
report}}. Each device must pass the same branch roster and common support floor.
No complete-case deletion, weighting by apparent trace length or fold-level
independence claim. Equal-wafer weighting is not evidence of wafer extrapolation.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
    from .audit_wafer_paired_randomization import _enforce_budget
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded
    from audit_wafer_paired_randomization import _enforce_budget

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
SHA = re.compile(r"[0-9a-f]{64}")
EXACT = re.compile(r"-?[0-9]{1,1300}(?:/[1-9][0-9]{0,1299}|\.[0-9]{1,36})?")
UNRESOLVED = {"unknown", "unresolved", "missing", "none", "null", "na", "n_a", "n-a", "n.a.", "nan"}
POLICIES = ("EQUAL_DEVICE", "EQUAL_WAFER")
LIMIT = 4096
BRANCH_LIMIT = 64
SCORES = ("candidate", "baseline")
NUMS = tuple(f"macro_equal_branch_{arm}_mae_a" for arm in SCORES)
DELTA = "macro_candidate_minus_baseline_mae_a"
SCOPE = "DECLARED_PWL_OBSERVED_COMMON_DOMAIN_ONLY"


def _keys(obj, fields):
    if type(obj) is not dict or obj.keys() != set(fields):
        raise ValueError("unexpected population curve receipt fields")


def _id(value):
    if type(value) is not str or not ID.fullmatch(value) or value.casefold() in UNRESOLVED:
        raise ValueError("invalid canonical identifier")
    return value


def _num(value):
    if type(value) is int and abs(value).bit_length() <= 128:
        return Fraction(value)
    if type(value) is str and len(value) <= 2602 and EXACT.fullmatch(value):
        return _enforce_budget(Fraction(value))
    raise ValueError("invalid bounded exact curve quantity")


def _mean(values):
    total = Fraction()
    for v in values:
        total = _enforce_budget(total + v)
    return _enforce_budget(total / len(values))


def _device(report, branches, minimum):
    _keys(report, ("scope", "status", "branches", "min_common_fraction", *NUMS, DELTA))
    if report["scope"] != SCOPE or report["status"] not in ("PASS", "HOLD"):
        raise ValueError("unsupported device score scope or status")
    if _num(report["min_common_fraction"]) != minimum:
        raise ValueError("device support floor differs from plan")
    _keys(report["branches"], branches)
    if report["status"] == "HOLD":
        if any(report[key] is not None for key in (*NUMS, DELTA)):
            raise ValueError("held device cannot publish macro scores")
        return None

    by_arm = [[], []]
    for name in sorted(branches):
        b = report["branches"][name]
        _keys(b, ("status", "reason", "observed_domain_v", "candidate_domain_v",
                  "baseline_domain_v", "common_domain_v", "common_fraction",
                  "candidate_integral_a_v", "baseline_integral_a_v",
                  "candidate_mae_a_on_common", "baseline_mae_a_on_common"))
        obs, can, base, common, frac = map(_num, [b["observed_domain_v"], b["candidate_domain_v"],
                                                  b["baseline_domain_v"], b["common_domain_v"],
                                                  b["common_fraction"]])
        if (b["status"] != "PASS" or b["reason"] is not None or not 0 < common <= min(obs, can, base)
                or frac != common / obs or frac < minimum):
            raise ValueError("inconsistent shared branch support")
        for arm, means in zip(SCORES, by_arm, strict=True):
            area = _num(b[f"{arm}_integral_a_v"])
            average = _num(b[f"{arm}_mae_a_on_common"])
            if area < 0 or average != area / common:
                raise ValueError("inconsistent branch loss and integral")
            means.append(average)

    candidate, baseline = map(_mean, by_arm)
    if ([candidate, baseline, candidate - baseline] !=
            [_num(report[key]) for key in (*NUMS, DELTA)]):
        raise ValueError("inconsistent device macro loss")
    return candidate, baseline


def _contrast(rows):
    candidate = _mean([row[0] for row in rows])
    baseline = _mean([row[1] for row in rows])
    return {"candidate_mae_a": str(candidate), "baseline_mae_a": str(baseline),
            "candidate_minus_baseline_mae_a": str(_enforce_budget(candidate - baseline))}


def evaluate(plan, receipt):
    _keys(plan, ("primary", "min_common_fraction", "branches", "devices"))
    _keys(receipt, ("devices",))
    primary = plan["primary"]
    if primary not in POLICIES:
        raise ValueError("an explicit population target is required")
    minimum = _num(plan["min_common_fraction"])
    if not 0 < minimum <= 1:
        raise ValueError("support floor must be in (0,1]")
    names = plan["branches"]
    if type(names) is not list or not 1 <= len(names) <= BRANCH_LIMIT:
        raise ValueError("expected a nonempty bounded branch roster")
    branches = {_id(n) for n in names}
    if len(branches) != len(names):
        raise ValueError("duplicate branch")
    roster, reports = plan["devices"], receipt["devices"]
    if type(roster) is not dict or not 1 <= len(roster) <= LIMIT:
        raise ValueError("expected a nonempty bounded device roster")
    if type(reports) is not dict or len(reports) > LIMIT:
        raise ValueError("expected bounded device report mapping")
    wafers = defaultdict(list)
    counts = defaultdict(int)
    for device, wafer in roster.items():
        _id(device)
        counts[_id(wafer)] += 1
    for key in reports:
        _id(key)
    missing = sorted(roster.keys() - reports.keys())
    extra = sorted(reports.keys() - roster.keys())
    held = []
    for device in sorted(roster.keys() & reports.keys()):
        score = _device(reports[device], branches, minimum)
        if score is None:
            held.append(device)
        else:
            wafers[roster[device]].append(score)
    complete = not (missing or extra or held)
    result = {"scope": "COMPLETE_DECLARED_PAIRED_POPULATION_DESCRIPTIVE_ONLY",
              "status": "PASS" if complete else "HOLD", "primary": primary,
              "planned_device_count": len(roster), "paired_device_count": sum(map(len, wafers.values())),
              "planned_wafer_count": len(counts), "paired_wafer_count": len(wafers),
              "missing_devices": missing, "unexpected_devices": extra, "held_devices": held,
              "wafers": {w: {"planned_devices": n, "paired_devices": len(wafers.get(w, ())),
                            "contrast": _contrast(wafers[w]) if complete else None}
                         for w, n in sorted(counts.items())},
              "contrasts": None, "primary_contrast": None, "opposite_sign": None}
    if complete:
        by_wafer = [(_mean([row[0] for row in rows]), _mean([row[1] for row in rows]))
                    for rows in wafers.values()]
        out = {"EQUAL_DEVICE": _contrast([row for rows in wafers.values() for row in rows]),
               "EQUAL_WAFER": _contrast(by_wafer)}
        result.update(contrasts=out, primary_contrast=out[primary],
                      opposite_sign=(_num(out["EQUAL_DEVICE"]["candidate_minus_baseline_mae_a"])
                                     * _num(out["EQUAL_WAFER"]["candidate_minus_baseline_mae_a"]) < 0))
    return result


def _pinned(path, digest):
    if not SHA.fullmatch(digest):
        raise ValueError("expected lowercase external SHA-256")
    raw = read_bounded(path)
    if sha256(raw).hexdigest() != digest:
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    args = p.parse_args(argv)
    try:
        result = evaluate(_pinned(args.plan, args.expected_plan_sha256),
                          _pinned(args.receipt, args.expected_receipt_sha256))
        result.update(plan_sha256=args.expected_plan_sha256, receipt_sha256=args.expected_receipt_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
