#!/usr/bin/env python3
"""Audit a bounded passive contrast with signed, coupled source uncertainty.

Two externally pinned JSON files bind one coordinate context, primitive error
boxes and signed receipt rows. Receipt bands intersect those boxes; there is
no covariance model and no inference of independence between constrained
primitives. The residual is an independently bounded additive error. All
bounds are closed; a zero endpoint cannot certify a nonzero direction.
The target can report a single observed value or a closed observed_bounds
interval. In interval mode each observation value is independently possible
with every allowed error and residual; a nominal midpoint is not observed
evidence, and no statistical or physical dependence is inferred.
An optional plan's family_fault_policy has max_faulty_families and
receipt_families (each planned receipt digest maps to a declared family
digest, or null for a protected row). It permits dropping every row from
up to that many declared families as a single joint fault. The union over
maximal drop sets suffices because removing additional constraints can
only expand feasibility. Neither the family assignments nor the budget
are inferred or verified to describe actual physical sources. In this mode
vertices counts distinct points across the branch vertex lists, not the
vertices of a convexification. contrast_components preserves exact gaps;
contrast_bounds and contrast_width describe only the overall enclosure.
Optional require_receipt_plan_binding pins a declaration of the exact plan
bytes inside the receipt. A shared context and identical signed rows do not
by themselves prove this receipt belongs to the chosen hard-bounds analysis.
With target.observation_role_sha256 instead of a numeric target observation,
the frozen plan assigns a distinct role independently of the realized value.
This mode requires exact plan binding. The separately pinned receipt alone
carries target_observation (the same role plus observed or observed_bounds).
The role is an assignment, not a digest of the future observation bytes.
Optional require_observation_origin_binding adds a separately byte-pinned
origin ledger for that mode. It binds the plan and context, names each
calibration acquisition by its frozen receipt ID, and declares the target
acquisition, role and observed enclosure. The receipt echoes these acquisition
IDs; the target must not reuse any calibration acquisition. Calibration rows
may share an acquisition. When a nonzero family fault budget also applies,
all rows with the same acquisition must share one family assignment,
including protected status. A single failed capture must not consume
several family slots or survive dropping its own family. This does not
certify that distinct acquisitions fail independently.
The ledger must be independently sourced, not
derived from the receipt under audit; pins cannot prove this independence.
Distinct acquisition IDs do not establish statistical independence.

A nonempty bounded polytope has vertices even when its affine dimension is
lower than the number of coordinates. At each vertex the active normals
span the ambient space (otherwise a sufficiently small step in both null
directions stays feasible). Exhaustive full-rank active-set enumeration
therefore bounds the objective, including degenerate and singleton cases.

Receipt digests identify declarations, not wiring, execution, physical
calibration, confidence levels or proof that a precommit preceded acquisition.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields


MAX_BYTES = 32768
MAX_DIMENSION = 4
MAX_RECEIPTS = 6
MAX_FAMILY_FAULTS = 2
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")


def _schema(row, fields):
    if type(row) is not dict or row.keys() != set(fields.split()):
        raise ValueError("unexpected plan or receipt fields")


def _digest(value):
    if type(value) is not str or not DIGEST.fullmatch(value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _open(raw, expected):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded nonempty input")
    if sha256(raw).hexdigest() != _digest(expected):
        raise ValueError("input does not match externally pinned SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _interval(pair):
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("expected a closed interval")
    lo, hi = map(number, pair)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def _observation(row):
    if "observed_bounds" in row:
        return _interval(row["observed_bounds"])
    point = number(row["observed"])
    return point, point


def _vector(row, dimension):
    if type(row) is not list or len(row) != dimension:
        raise ValueError("signed row width differs from ordered primitive roster")
    result = tuple(map(number, row))
    if not any(result):
        raise ValueError("a signed row must be nonzero")
    return result


def _dot(left, right):
    return sum((i*j for i, j in zip(left, right)), Fraction(0))


def _linear_candidate(equalities, dimension):
    rows = [list(a) + [b] for a, b in equalities]
    for column in range(dimension):
        pivot = next((k for k in range(column, dimension) if rows[k][column]), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        q = rows[column][column]
        rows[column] = [v/q for v in rows[column]]
        budget(*rows[column])
        for j in range(dimension):
            if j != column and rows[j][column]:
                factor = rows[j][column]
                rows[j] = [u-factor*v for u, v in zip(rows[j], rows[column])]
                budget(*rows[j])
    return tuple(row[-1] for row in rows)


def _vertices(bands, dimension, *, active_solutions=None):
    inequalities = set()
    for a, (lo, hi) in bands:
        inequalities.add((a, hi))
        inequalities.add((tuple(-value for value in a), -lo))
    ordered = sorted(inequalities)
    vertices = set()
    for active in combinations(ordered, dimension):
        if active_solutions is None:
            point = _linear_candidate(active, dimension)
        else:
            # Equalities alone determine the candidate, including singularity.
            # The rest of this branch still controls whether it is feasible.
            if active not in active_solutions:
                active_solutions[active] = _linear_candidate(active, dimension)
            point = active_solutions[active]
        if point is not None and all(_dot(a, point) <= b for a, b in ordered):
            vertices.add(point)
    return vertices


def _fault_policy(policy, expected, forbidden):
    _schema(policy, "max_faulty_families receipt_families")
    limit = policy["max_faulty_families"]
    roster = policy["receipt_families"]
    if type(roster) is not dict or roster.keys() != expected.keys():
        raise ValueError("family roster must name exactly the frozen receipt IDs")
    memberships = {key: None if value is None else _digest(value)
                   for key, value in roster.items()}
    families = sorted({value for value in memberships.values() if value is not None})
    if forbidden.intersection(families):
        raise ValueError("family identity aliases a declaration or receipt role")
    if type(limit) is not int or not 0 <= limit <= min(MAX_FAMILY_FAULTS, len(families)):
        raise ValueError("invalid capped family-fault budget")
    return limit, memberships, families


def _closed_union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def _fault_bounds(result, names, box, actual, objective, observed, residual, policy):
    limit, memberships, families = policy
    lower, upper, intervals, branches, vertices = [], [], [], [], set()
    # One audit shares one dimension and at most twenty unique halfspaces.
    # Cache at most C(20,4) solves, never a branch-dependent feasibility result.
    active_solutions = {} if 0 < limit < len(families) else None
    for dropped in combinations(families, limit):
        points = _vertices(box + [actual[k] for k in sorted(actual)
                                  if memberships[k] not in dropped], len(names),
                           active_solutions=active_solutions)
        branch = {"dropped_family_sha256": list(dropped), "vertices": len(points)}
        branches.append(branch)
        if not points:
            continue
        vertices.update(points)
        scored = [(_dot(objective, point), point) for point in points]
        lo, witness_lo = min(scored)
        hi, witness_hi = max(scored)
        interval = (observed[0]-hi-residual[1], observed[1]-lo-residual[0])
        budget(lo, hi, *interval)
        intervals.append(interval)
        branch["coupled_error_bounds"] = list(map(str, (lo, hi)))
        branch["contrast_bounds"] = list(map(str, interval))
        lower.append((lo, witness_lo, dropped))
        upper.append((hi, witness_hi, dropped))
    result = {**result, "family_fault_evidence": {
        "max_faulty_families": limit, "drop_sets": branches,
        "feasible_drop_sets": len(intervals),
    }}
    if not intervals:
        return {**result, "status": "HOLD", "reason": "EMPTY_FEASIBLE_SET"}
    lo, witness_lo, drop_lo = min(lower)
    hi, witness_hi, drop_hi = max(upper)
    components = _closed_union(intervals)
    contrast_lo, contrast_hi = components[0][0], components[-1][1]
    width = contrast_hi-contrast_lo
    budget(width)
    direction = ("POSITIVE" if contrast_lo > 0 else
                 "NEGATIVE" if contrast_hi < 0 else None)
    if direction is None:
        reason = ("ZERO_NOT_EXCLUDED" if any(a <= 0 <= b for a, b in components)
                  else "DIRECTION_VARIES_BY_FAMILY")
    else:
        reason = "STRICT_DIRECTION_CERTIFIED"
    return {**result, "status": "PASS" if direction else "HOLD",
            "reason": reason, "direction": direction, "vertices": len(vertices),
            "coupled_error_bounds": list(map(str, (lo, hi))),
            "contrast_bounds": list(map(str, (contrast_lo, contrast_hi))),
            "contrast_width": str(width),
            "contrast_components": [list(map(str, component)) for component in components],
            "witness_lo": dict(zip(names, map(str, witness_lo))),
            "witness_hi": dict(zip(names, map(str, witness_hi))),
            "witness_lo_dropped_family_sha256": list(drop_lo),
            "witness_hi_dropped_family_sha256": list(drop_hi)}


def _check_origins(ledger, plan_sha, context, target_role, calibration_origins,
                   target_origin, observed, reserved):
    _schema(ledger, "analysis_plan_sha256 context_sha256 calibration_acquisitions target")
    if (_digest(ledger["analysis_plan_sha256"]) != plan_sha or
            _digest(ledger["context_sha256"]) != context):
        return "FROZEN_ORIGIN_LEDGER_DOMAIN_MISMATCH"
    ledger_target = ledger["target"]
    if type(ledger_target) is not dict:
        raise ValueError("invalid origin ledger target")
    _schema(ledger_target, "observation_role_sha256 acquisition_sha256 " +
            ("observed_bounds" if "observed_bounds" in ledger_target else "observed"))
    planned_target = _digest(ledger_target["acquisition_sha256"])
    roster = ledger["calibration_acquisitions"]
    if type(roster) is not dict or len(roster) > MAX_RECEIPTS:
        raise ValueError("invalid origin ledger roster")
    origins = {_digest(role): _digest(origin) for role, origin in roster.items()}
    if (_digest(ledger_target["observation_role_sha256"]) != target_role or
            origins != calibration_origins or planned_target != target_origin or
            _observation(ledger_target) != observed):
        return "FROZEN_OBSERVATION_ORIGINS_MISMATCH"
    if target_origin in origins.values() or target_origin in reserved:
        return "TARGET_ORIGIN_REUSES_CALIBRATION_OR_DECLARATION"
    return None


def audit(plan_raw, plan_sha, receipt_raw, receipt_sha, *,
          origin_raw=None, origin_sha=None):
    if _digest(plan_sha) == _digest(receipt_sha):
        raise ValueError("plan and receipt must have distinct byte identities")
    plan = _open(plan_raw, plan_sha)
    receipt = _open(receipt_raw, receipt_sha)
    grouped = type(plan) is dict and "family_fault_policy" in plan
    bound = type(plan) is dict and "require_receipt_plan_binding" in plan
    pin_origins = type(plan) is dict and "require_observation_origin_binding" in plan
    _schema(plan, "context_sha256 primitives receipt_rows target"
            + (" require_observation_origin_binding" if pin_origins else "")
            + (" family_fault_policy" if grouped else "")
            + (" require_receipt_plan_binding" if bound else ""))
    if bound and plan["require_receipt_plan_binding"] is not True:
        raise ValueError("require_receipt_plan_binding must be true when present")
    target = plan["target"]
    receipt_target = type(target) is dict and "observation_role_sha256" in target
    if receipt_target and not bound:
        raise ValueError("a receipt-sourced target requires exact plan binding")
    if pin_origins and (plan["require_observation_origin_binding"] is not True or
                        not receipt_target):
        raise ValueError("origin binding requires a receipt-sourced target and true opt-in")
    if (origin_raw is None) != (origin_sha is None) or (origin_raw is not None and not pin_origins):
        raise ValueError("origin ledger bytes and pin must be supplied together for opted-in plans")
    has_target_observation = type(receipt) is dict and "target_observation" in receipt
    has_plan = type(receipt) is dict and "analysis_plan_sha256" in receipt
    _schema(receipt, "context_sha256 observations"
            + (" analysis_plan_sha256" if bound and has_plan else "")
            + (" target_observation" if receipt_target and has_target_observation else ""))
    claimed_plan = _digest(receipt["analysis_plan_sha256"]) if has_plan else None
    context = _digest(plan["context_sha256"])
    if context in {plan_sha, receipt_sha}:
        raise ValueError("context must not alias the input bytes")
    observed_context = _digest(receipt["context_sha256"])
    primitives = plan["primitives"]
    if type(primitives) is not list or not 1 <= len(primitives) <= MAX_DIMENSION:
        raise ValueError("need one to four primitives")
    dimension = len(primitives)
    names, box = [], []
    for primitive in primitives:
        _schema(primitive, "name bounds")
        name = primitive["name"]
        if type(name) is not str or not NAME.fullmatch(name) or name in names:
            raise ValueError("primitive names must be unique bounded identifiers")
        bounds = _interval(primitive["bounds"])
        row = tuple(Fraction(len(names) == j) for j in range(dimension))
        box.append((row, bounds))
        names.append(name)

    plan_rows = plan["receipt_rows"]
    if type(plan_rows) is not dict or not 1 <= len(plan_rows) <= MAX_RECEIPTS:
        raise ValueError("need one to six distinct planned receipt IDs")
    forbidden = {context, plan_sha, receipt_sha}
    expected = {_digest(k): _vector(v, dimension) for k, v in plan_rows.items()}
    observations = receipt["observations"]
    if type(observations) is not dict or len(observations) > MAX_RECEIPTS:
        raise ValueError("invalid receipt roster")
    actual, calibration_origins = {}, {}
    for k, v in observations.items():
        _schema(v, "signed_row bounds" + (" acquisition_sha256" if pin_origins else ""))
        if pin_origins:
            calibration_origins[_digest(k)] = _digest(v["acquisition_sha256"])
        actual[_digest(k)] = (_vector(v["signed_row"], dimension), _interval(v["bounds"]))
    if forbidden.intersection(expected.keys() | actual.keys()):
        raise ValueError("receipt identity aliases a declaration role")

    reserved = forbidden | expected.keys() | actual.keys()
    has_observed_bounds = type(target) is dict and "observed_bounds" in target
    observation_field = ("observation_role_sha256" if receipt_target else
                         "observed_bounds" if has_observed_bounds else "observed")
    _schema(target, "signed_row independent_residual_bounds " + observation_field)
    target_role = _digest(target["observation_role_sha256"]) if receipt_target else None
    if target_role in reserved:
        raise ValueError("target observation identity aliases a calibration or declaration role")

    policy = (_fault_policy(plan["family_fault_policy"], expected, reserved | {target_role})
              if grouped else None)

    objective = _vector(target["signed_row"], dimension)
    observed = None if receipt_target else _observation(target)
    residual_lo, residual_hi = _interval(target["independent_residual_bounds"])
    result = {"scope": "DECLARED_HARD_BOUNDS_ONLY", "plan_sha256": plan_sha,
              "receipt_sha256": receipt_sha, "context_sha256": context}

    if bound:
        result["declared_analysis_plan_matches"] = claimed_plan == plan_sha
        if claimed_plan != plan_sha:
            return {**result, "status": "HOLD",
                    "reason": "FROZEN_ANALYSIS_PLAN_BINDING_NOT_CERTIFIED",
                    "binding_missing": not has_plan}

    missing = sorted(expected.keys()-actual.keys())
    unexpected = sorted(actual.keys()-expected.keys())
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k][0])
    if observed_context != context or missing or unexpected or changed:
        return {**result, "status": "HOLD", "reason": "FROZEN_RECEIPTS_MISMATCH",
                "context_matches": observed_context == context, "missing": missing,
                "unexpected": unexpected, "signed_row_mismatches": changed}

    if receipt_target:
        observation = receipt["target_observation"] if has_target_observation else None
        if has_target_observation:
            has_observed_bounds = type(observation) is dict and "observed_bounds" in observation
            _schema(observation, "observation_role_sha256 "
                    + ("observed_bounds" if has_observed_bounds else "observed")
                    + (" acquisition_sha256" if pin_origins else ""))
            actual_role = _digest(observation["observation_role_sha256"])
        else:
            actual_role = None
        if actual_role != target_role:
            return {**result, "status": "HOLD", "reason": "FROZEN_TARGET_ROLE_NOT_CERTIFIED",
                    "target_observation_missing": not has_target_observation}
        result["target_observation_role_sha256"] = target_role
        observed = _observation(observation)
        if pin_origins:
            if origin_raw is None:
                return {**result, "status": "HOLD", "reason": "ORIGIN_LEDGER_MISSING"}
            protected = reserved | {target_role} | (set(policy[2]) if policy else set())
            if _digest(origin_sha) in protected:
                raise ValueError("origin ledger pin aliases a receipt or declaration role")
            ledger = _open(origin_raw, origin_sha)
            failure = _check_origins(ledger, plan_sha, context, target_role,
                                     calibration_origins, _digest(observation["acquisition_sha256"]),
                                     observed, protected | {origin_sha})
            if failure:
                return {**result, "status": "HOLD", "reason": failure}
            result["origin_ledger_sha256"] = origin_sha
            result["target_acquisition_sha256"] = observation["acquisition_sha256"]
    if pin_origins and policy is not None and policy[0] > 0:
        memberships = policy[1]
        origin_assignments = {}
        for role, acquisition in calibration_origins.items():
            origin_assignments.setdefault(acquisition, set()).add(memberships[role])
        split_origins = sorted(acquisition for acquisition, assignments
                               in origin_assignments.items() if len(assignments) > 1)
        if split_origins:
            return {**result, "status": "HOLD",
                    "reason": "CALIBRATION_ORIGIN_SPLIT_ACROSS_FAULT_FAMILIES",
                    "split_acquisition_sha256": split_origins}
    if has_observed_bounds:
        result["observed_bounds"] = list(map(str, observed))
    if grouped:
        return _fault_bounds(result, names, box, actual, objective, observed,
                             (residual_lo, residual_hi), policy)

    points = _vertices(box + [actual[k] for k in sorted(actual)], dimension)
    if not points:
        return {**result, "status": "HOLD", "reason": "EMPTY_FEASIBLE_SET"}
    scored = [(_dot(objective, point), point) for point in points]
    lo, witness_lo = min(scored)
    hi, witness_hi = max(scored)
    truth = observed[0]-hi-residual_hi, observed[1]-lo-residual_lo
    budget(lo, hi, *truth)
    direction = ("POSITIVE" if truth[0] > 0 else
                 "NEGATIVE" if truth[1] < 0 else None)
    return {**result, "status": "PASS" if direction else "HOLD",
            "reason": "STRICT_DIRECTION_CERTIFIED" if direction else "ZERO_NOT_EXCLUDED",
            "direction": direction, "vertices": len(points),
            "coupled_error_bounds": [str(lo), str(hi)], "contrast_bounds": list(map(str, truth)),
            "witness_lo": dict(zip(names, map(str, witness_lo))),
            "witness_hi": dict(zip(names, map(str, witness_hi)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--origin-ledger", type=Path)
    parser.add_argument("--origin-ledger-sha256")
    args = parser.parse_args()
    try:
        origin_raw = None
        if args.origin_ledger is not None:
            with args.origin_ledger.open("rb") as origin:
                origin_raw = origin.read(MAX_BYTES+1)
        with args.plan.open("rb") as plan, args.receipt.open("rb") as receipt:
            result = audit(plan.read(MAX_BYTES+1), args.plan_sha256,
                           receipt.read(MAX_BYTES+1), args.receipt_sha256,
                           origin_raw=origin_raw, origin_sha=args.origin_ledger_sha256)
    except (ValueError, OSError, RecursionError) as error:
        print(f"invalid joint passive audit input: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
