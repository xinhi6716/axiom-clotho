#!/usr/bin/env python3
"""Check frozen portable Ridge queries against per-coordinate training ranges.

Only devices with a non-null target at a coordinate contribute to that
coordinate's ranges, matching the fit mask. A range pass is not joint support,
physical lineage, prediction accuracy, or a verification of training itself.
Optionally pin a separate complete device-to-physical-owner crosswalk. This
rejects aliases of the same physical device appearing on opposite sides;
validated declarations are not independent authentication of device identity.
An optional complete owner-to-process-group declaration separately enforces a
held-process split. A held device alone does not establish a held process.
The same declaration permits a coordinate-local donor census under the exact
fit mask. Counts neither change the fitted model nor certify independent
donors, adequate statistical support, or predictive performance.
The explicit owner-deletion diagnostic intersects marginal ranges after
removing all rows of each declared owner in turn, without refitting.
The separate process-deletion diagnostic deletes each whole declared process
group in turn, including all owners and aliases that belong to that group.
Each requested deletion audit also reports which queries survive all such
deletions at all fitted coordinates. A known violation dominates an unknown
coordinate; otherwise insufficient local donors holds the decision. Neither
diagnostic is a validation split or evidence of predictive accuracy.
The explicit witness option adds the lexicographically first declared
deletion label excluding each violated side, and its surviving endpoint.
The separate process-plus-owner diagnostic removes a whole local process and
one owner from a different local process in the same scenario. Its marginal
intersection describes only the recorded training geometry, not performance.
Its query report gives exact exclusion witnesses and distinguishes joint-only
feature-side failures from those already present before deletion or after a
single deletion, at the same fitted coordinate. Unfitted cells stay outside
the scope; no assertion is made about refitting or arbitrary deletion sets.
"""
import argparse
import json
from fractions import Fraction
from heapq import nsmallest
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import (
        IDENT, export, fields, items, match, pinned, query_number, read_artifact,
    )
    from .predict_curve_masked_ridge import _rows
else:
    from predict_curve_from_saved_ridge import (
        IDENT, export, fields, items, match, pinned, query_number, read_artifact,
    )
    from predict_curve_masked_ridge import _rows

MAX_WORK = 250_000


def physical_owner_partition(doc, training_ids, query_ids):
    has_groups = isinstance(doc, dict) and "physical_owner_to_process_group" in doc
    fields(doc, {"device_to_physical_owner", "physical_owner_to_process_group"}
           if has_groups else {"device_to_physical_owner"})
    owners = doc["device_to_physical_owner"]
    fields(owners, training_ids | query_ids)
    if any(not match(owner, IDENT) for owner in owners.values()):
        raise ValueError("invalid physical owner identifier")
    train_owners = {owners[k] for k in training_ids}
    query_owners = {owners[k] for k in query_ids}
    if train_owners & query_owners:
        raise ValueError("training and query physical owner overlap")
    result = {"status": "DISJOINT_DECLARED_PHYSICAL_OWNERS",
              "training_owners": len(train_owners), "query_owners": len(query_owners)}
    if has_groups:
        groups = doc["physical_owner_to_process_group"]
        fields(groups, train_owners | query_owners)
        if any(not match(group, IDENT) for group in groups.values()):
            raise ValueError("invalid process group identifier")
        train_groups = {groups[k] for k in train_owners}
        query_groups = {groups[k] for k in query_owners}
        if train_groups & query_groups:
            raise ValueError("training and query process group overlap")
        result["process_group_partition"] = {
            "status": "DISJOINT_DECLARED_PROCESS_GROUPS",
            "training_groups": len(train_groups), "query_groups": len(query_groups),
        }
    return result


def _label_extrema(labeled_rows):
    extrema = {}
    for label, row in labeled_rows:
        if label not in extrema:
            extrema[label] = [list(row), list(row)]
            continue
        lows, highs = extrema[label]
        for k, x in enumerate(row):
            lows[k], highs[k] = min(lows[k], x), max(highs[k], x)
    return extrema


def _grouped_deletion_intersection(labeled_rows, names, *, insufficient_status, witnesses=False):
    """Return the closed marginal intersection under any one label deletion."""
    extrema = _label_extrema(labeled_rows)
    if len(extrema) < 2:
        return {"status": insufficient_status, "features": None,
                **({"_local_labels": sorted(extrema)} if witnesses else {})}
    features = []
    evidence = []
    first_label = min(extrema)
    for k, name in enumerate(names):
        # Removing the group with the most extreme endpoint attains the
        # worst endpoint. Ties from distinct groups count separately.
        low_pair = nsmallest(2, ((e[0][k], label) for label, e in extrema.items()))
        high_pair = nsmallest(2, ((-e[1][k], label) for label, e in extrema.items()))
        lo, hi = low_pair[1][0], -high_pair[1][0]
        if witnesses:
            evidence.append((first_label, low_pair, high_pair))
        features.append({"feature": name, "lower": str(lo), "upper": str(hi),
                         "status": "NONEMPTY" if lo <= hi else "EMPTY"})
    return {"status": ("EMPTY_MARGINAL_INTERSECTION" if any(f["status"] == "EMPTY" for f in features)
                       else "NONEMPTY_MARGINAL_INTERSECTION"), "features": features,
            **({"_witness_evidence": evidence} if witnesses else {})}


def owner_deletion_intersection(labeled_rows, names, *, witnesses=False):
    return _grouped_deletion_intersection(
        labeled_rows, names, insufficient_status="HOLD_FEWER_THAN_TWO_OWNERS", witnesses=witnesses)


def process_deletion_intersection(labeled_rows, names, *, witnesses=False):
    return _grouped_deletion_intersection(
        labeled_rows, names, insufficient_status="HOLD_FEWER_THAN_TWO_PROCESS_GROUPS", witnesses=witnesses)


def process_and_owner_deletion_intersection(labeled_rows, names, owner_to_process, *, evidence=False):
    """Intersect ranges across joint loss of one process and another owner."""
    extrema = _label_extrema(labeled_rows)
    processes = {}
    for owner in extrema:
        group = owner_to_process[owner]
        processes[group] = processes.get(group, 0) + 1
    scenarios = max(0, len(processes)-1) * len(extrema)
    result = {"eligible_deletion_pairs": scenarios}
    if not scenarios:
        return {**result, "status": "HOLD_NO_ELIGIBLE_PROCESS_OWNER_PAIR", "features": None}
    if len(processes) == 2 and min(processes.values()) == 1:
        return {**result, "status": "HOLD_A_JOINT_DELETION_LEAVES_NO_LOCAL_DONORS", "features": None}

    def worst_min(values):
        first = nsmallest(2, values)
        # If the deleted process includes neither of the first two owners,
        # the surviving minimum after another owner deletion is still second.
        # Only at most two process labels can change that endpoint.
        affected = {group for _, group, _ in first}
        def candidate(gone, pair):
            return pair[1][0], gone, pair[0][2]

        candidates = [candidate(gone, nsmallest(2, (v for v in values if v[1] != gone)))
                      for gone in affected]
        if len(affected) != len(processes):
            candidates.append(candidate(min(processes.keys() - affected), first))
        return min(candidates, key=lambda x: (-x[0], x[1], x[2]))

    features, proofs = [], []
    for k, name in enumerate(names):
        by_low = [(e[0][k], owner_to_process[o], o) for o, e in extrema.items()]
        by_high = [(-e[1][k], owner_to_process[o], o) for o, e in extrema.items()]
        left, right = worst_min(by_low), worst_min(by_high)
        lo, hi = left[0], -right[0]
        if evidence:
            def comparison(values):
                first, second = nsmallest(2, values)
                other = min(v for v in values if v[1] != first[1])
                return first[0], second[0], other[0]

            proofs.append((left, right, comparison(by_low), comparison(by_high)))
        features.append({"feature": name, "lower": str(lo), "upper": str(hi),
                         "status": "NONEMPTY" if lo <= hi else "EMPTY"})
    return {**result, "features": features,
            **({"_joint_evidence": proofs} if evidence else {}),
            "status": ("EMPTY_MARGINAL_INTERSECTION" if any(x["status"] == "EMPTY" for x in features)
                       else "NONEMPTY_MARGINAL_INTERSECTION")}


def _joint_deletion_query_results(coordinates, frozen):
    """Report concrete side exclusions; classify on the same coordinate/side."""
    fitted = [c for c in coordinates if c["status"] != "HOLD_NO_FITTED_MODEL"]
    holds = [c["coordinate_index"] for c in fitted if c["features"] is None]
    out = []
    for key, point in sorted(frozen.items()):
        violations = []
        for c in fitted:
            if c["features"] is None:
                continue
            for value, feature, (left, right, single_low, single_high) in zip(
                    point, c["features"], c["_joint_evidence"], strict=True):
                for side, sign, witness, bounds in (
                    ("below", 1, left, single_low), ("above", -1, right, single_high)
                ):
                    endpoint, group, owner = witness
                    x = sign * value
                    if x >= endpoint:
                        continue
                    before, owner_only, process_only = (x < bound for bound in bounds)
                    violations.append({
                        "coordinate_index": c["coordinate_index"],
                        "feature": feature["feature"], "side": side,
                        "gap": str(endpoint - x),
                        "removed_process_group": group, "removed_other_owner": owner,
                        "surviving_endpoint": str(sign * endpoint),
                        "outside_before_deletion": before,
                        "outside_after_some_single_owner_deletion": owner_only,
                        "outside_after_some_single_process_deletion": process_only,
                        "joint_only_on_this_coordinate_feature_side":
                            not (before or owner_only or process_only),
                    })
        out.append({
            "device_id": key,
            "status": (
                "OUTSIDE_JOINT_DELETION_MARGINAL_SUPPORT" if violations else
                "HOLD_NO_FITTED_MODEL" if not fitted else
                "HOLD_INSUFFICIENT_JOINT_DELETION_DONORS" if holds else
                "INSIDE_ALL_JOINT_DELETION_MARGINAL_RANGES"
            ),
            "violations": violations, "held_coordinate_indices": holds,
        })
    return out


def _failure_witnesses(value, evidence):
    first_label, lowers, neg_uppers = evidence
    result = []
    # For either side, either all deletions fail even before deletion, or
    # only deletion of the sole extremal label can newly fail. Rank labels
    # independently of input order and keep the actual remaining endpoint.
    for side, x, pairs in (("below", value, lowers), ("above", -value, neg_uppers)):
        if x >= pairs[1][0]:
            continue
        label = first_label if x < pairs[0][0] else pairs[0][1]
        endpoint = pairs[1 if label == pairs[0][1] else 0][0]
        result.append({"removed_label": label, "side": side,
                       "surviving_endpoint": str(endpoint if side == "below" else -endpoint)})
    return result


def _deletion_query_results(coordinates, frozen, *, witnesses=False):
    """Evaluate intersection membership without changing the original queries."""
    available = []
    holds = []
    fitted = False
    hold_witnesses = []
    for coord in coordinates:
        index = coord["coordinate_index"]
        if coord["status"] == "HOLD_NO_FITTED_MODEL":
            continue
        fitted = True
        if coord["features"] is None:
            holds.append(index)
            if witnesses:
                labels = coord["_local_labels"]
                hold_witnesses.append({"coordinate_index": index,
                                       "reason": "REMOVAL_LEAVES_NO_LOCAL_DONORS" if labels
                                       else "NO_LOCAL_DONORS",
                                       "removed_label": labels[0] if labels else None})
            continue
        available.append((index, [
            (f["feature"], Fraction(f["lower"]), Fraction(f["upper"]))
            for f in coord["features"]
        ], coord.get("_witness_evidence")))
    out = []
    for key, x in sorted(frozen.items()):
        failures = []
        for index, bounds, evidence in available:
            gaps = []
            for k, (val, (name, lo, hi)) in enumerate(zip(x, bounds, strict=True)):
                previous = len(gaps)
                if lo > hi:
                    gaps.append({"feature": name, "side": "empty_intersection"})
                elif val < lo:
                    gaps.append({"feature": name, "side": "below", "gap": str(lo-val)})
                elif val > hi:
                    gaps.append({"feature": name, "side": "above", "gap": str(val-hi)})
                if witnesses and len(gaps) > previous:
                    gaps[-1]["failure_witnesses"] = _failure_witnesses(val, evidence[k])
            if gaps:
                failures.append({"coordinate_index": index, "gaps": gaps})
        status = (
            "OUTSIDE_SINGLE_DELETION_MARGINAL_SUPPORT" if failures else
            "HOLD_NO_FITTED_MODEL" if not fitted else
            "HOLD_INSUFFICIENT_DELETION_DONORS" if holds else
            "INSIDE_ALL_SINGLE_DELETION_MARGINAL_RANGES"
        )
        out.append({"device_id": key, "status": status, "violations": failures,
                    "held_fitted_coordinates": holds,
                    **({"held_coordinate_witnesses": hold_witnesses} if witnesses else {})})
    return out


def audit(artifact, report, train, queries, *, train_sha256, owner_map=None,
          audit_owner_deletion=False, audit_process_deletion=False,
          audit_deletion_witnesses=False, audit_process_and_owner_deletion=False):
    if type(audit_process_and_owner_deletion) is not bool:
        raise ValueError("expected boolean process-plus-owner deletion audit flag")
    if type(audit_deletion_witnesses) is not bool:
        raise ValueError("expected boolean deletion witness flag")
    if audit_deletion_witnesses and not (audit_owner_deletion or audit_process_deletion):
        raise ValueError("deletion witnesses require an enabled deletion audit")
    if type(audit_owner_deletion) is not bool:
        raise ValueError("expected boolean owner-deletion audit flag")
    if type(audit_process_deletion) is not bool:
        raise ValueError("expected boolean process-deletion audit flag")
    if audit_owner_deletion and owner_map is None:
        raise ValueError("owner-deletion audit requires a pinned physical owner map")
    names, _, weights = read_artifact(artifact)
    if artifact != export(report) or report.get("train_sha256") != train_sha256:
        raise ValueError("artifact or training bytes do not match fitted report")
    fields(queries, {"features", "rows"})
    if queries["features"] != names:
        raise ValueError("query feature order or identity does not match artifact")
    p, m = len(names), len(weights)
    # Keep ranges in original feature units, not normalized predictor units.
    training = _rows(train, p, m, [1] * p, True)
    queries = items(queries["rows"], 1, 2048)
    if p * m * (len(training) + len(queries)) > MAX_WORK:
        raise ValueError("query range audit work limit exceeded")
    frozen = {}
    for row in queries:
        fields(row, {"device_id", "x"})
        key = row["device_id"]
        if not match(key, IDENT) or key in frozen:
            raise ValueError("invalid or duplicate query ID")
        if key in training:
            raise ValueError("query and training canonical device overlap")
        frozen[key] = tuple(map(query_number, items(row["x"], p, p)))

    partition = (None if owner_map is None else
                 physical_owner_partition(owner_map, set(training), set(frozen)))
    observed_support, owner_deletion, process_deletion, joint_deletion = [], [], [], []
    owners = {} if partition is None else owner_map["device_to_physical_owner"]
    groups = None if partition is None else owner_map.get("physical_owner_to_process_group")
    if (audit_process_deletion or audit_process_and_owner_deletion) and groups is None:
        raise ValueError("process-deletion audit requires a pinned owner-to-process map")
    ranges, query_outcomes = [], {key: [] for key in sorted(frozen)}
    for i, (grid, model, recorded) in enumerate(
        zip(artifact["grid"], weights, report["models"], strict=True)
    ):
        observed, labeled_rows, process_rows = [], [], []
        donating_owners = set()
        for key, (x, y) in training.items():
            if y[i] is not None:
                observed.append(x)
                if partition is not None:
                    donating_owners.add(owners[key])
                    if audit_owner_deletion or audit_process_and_owner_deletion:
                        labeled_rows.append((owners[key], x))
                    if audit_process_deletion:
                        process_rows.append((groups[owners[key]], x))
        if len(observed) != recorded["observed_devices"]:
            raise ValueError("training mask does not match fitted report counts")
        if partition is not None:
            support = {
                "coordinate_index": i,
                "observed_rows": len(observed),
                "declared_physical_owners": len(donating_owners),
                "fitted_row_minimum_met_by_declared_owner_count":
                    len(donating_owners) >= report["min_devices"],
            }
            if groups is not None:
                support["declared_process_groups"] = len({groups[o] for o in donating_owners})
            observed_support.append(support)
        if audit_owner_deletion:
            diagnostic = ({"status": "HOLD_NO_FITTED_MODEL", "features": None}
                          if model is None else owner_deletion_intersection(labeled_rows, names, witnesses=audit_deletion_witnesses))
            owner_deletion.append({"coordinate_index": i, **diagnostic})
        if audit_process_deletion:
            diagnostic = ({"status": "HOLD_NO_FITTED_MODEL", "features": None}
                          if model is None else process_deletion_intersection(process_rows, names, witnesses=audit_deletion_witnesses))
            process_deletion.append({"coordinate_index": i, **diagnostic})
        if audit_process_and_owner_deletion:
            diagnostic = ({"status": "HOLD_NO_FITTED_MODEL", "features": None}
                          if model is None else process_and_owner_deletion_intersection(labeled_rows, names, groups, evidence=True))
            joint_deletion.append({"coordinate_index": i, **diagnostic})
        if model is None:
            ranges.append({**grid, "status": "NO_FITTED_MODEL",
                           "observed_devices": len(observed), "ranges": None})
            continue
        bounds = [(min(values), max(values)) for values in zip(*observed, strict=True)]
        ranges.append({
            **grid, "status": "FITTED", "observed_devices": len(observed),
            "ranges": [{"feature": name, "min": str(lo), "max": str(hi)}
                       for name, (lo, hi) in zip(names, bounds, strict=True)],
        })
        for key, violations in query_outcomes.items():
            gaps = []
            for name, x, (lo, hi) in zip(names, frozen[key], bounds, strict=True):
                if x < lo:
                    gaps.append({"feature": name, "side": "below", "gap": str(lo - x)})
                elif x > hi:
                    gaps.append({"feature": name, "side": "above", "gap": str(x - hi)})
            if gaps:
                violations.append({"coordinate_index": i, "gaps": gaps})

    fitted = sum(model is not None for model in weights)
    result = {
        "scope": "PORTABLE_MASKED_RIDGE_MARGINAL_QUERY_SUPPORT_NOT_JOINT",
        "fitted_coordinates": fitted,
        "coordinates": ranges,
        "queries": [
            {"device_id": key, "status":
             "OUTSIDE_RANGE" if gaps else
             "HOLD_NO_FITTED_MODEL" if not fitted else
             "INSIDE_MARGINAL_RANGES_FOR_FITTED_COORDINATES",
             "violations": gaps}
            for key, gaps in query_outcomes.items()
        ],
    }
    if partition is not None:
        result["physical_owner_partition"] = partition
        result["physical_owner_coordinate_support"] = observed_support
    if audit_owner_deletion:
        result["leave_one_declared_owner_out_ranges"] = owner_deletion
        result["leave_one_declared_owner_out_queries"] = _deletion_query_results(
            owner_deletion, frozen, witnesses=audit_deletion_witnesses)
    if audit_process_deletion:
        result["leave_one_declared_process_group_out_ranges"] = process_deletion
        result["leave_one_declared_process_group_out_queries"] = _deletion_query_results(
            process_deletion, frozen, witnesses=audit_deletion_witnesses)
    if audit_process_and_owner_deletion:
        result["leave_one_process_and_other_owner_out_queries"] = _joint_deletion_query_results(
            joint_deletion, frozen)
        for coord in joint_deletion:
            coord.pop("_joint_evidence", None)
        result["leave_one_process_and_other_owner_out_ranges"] = joint_deletion
    for coord in owner_deletion + process_deletion:
        coord.pop("_local_labels", None)
        coord.pop("_witness_evidence", None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("artifact", "report", "train", "queries")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--physical-owner-map", type=Path)
    parser.add_argument("--expected-physical-owner-map-sha256")
    parser.add_argument("--audit-owner-deletion", action="store_true")
    parser.add_argument("--audit-process-deletion", action="store_true")
    parser.add_argument("--audit-deletion-witnesses", action="store_true")
    parser.add_argument("--audit-process-and-owner-deletion", action="store_true")
    a = parser.parse_args(argv)
    if (a.physical_owner_map is None) != (a.expected_physical_owner_map_sha256 is None):
        parser.error("physical owner map and SHA-256 must be supplied together")
    pins = {name + "_sha256": getattr(a, "expected_" + name + "_sha256") for name in names}
    try:
        docs = [pinned(getattr(a, name), pins[name + "_sha256"]) for name in names]
        scope = None
        if a.physical_owner_map is not None:
            scope = pinned(a.physical_owner_map, a.expected_physical_owner_map_sha256)
            if scope is None:
                raise ValueError("expected a physical owner crosswalk object")
            pins["physical_owner_map_sha256"] = a.expected_physical_owner_map_sha256
        result = {**audit(*docs, train_sha256=pins["train_sha256"], owner_map=scope,
                          audit_owner_deletion=a.audit_owner_deletion,
                          audit_process_deletion=a.audit_process_deletion,
                          audit_deletion_witnesses=a.audit_deletion_witnesses,
                          audit_process_and_owner_deletion=a.audit_process_and_owner_deletion), **pins}
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"portable Ridge range audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
