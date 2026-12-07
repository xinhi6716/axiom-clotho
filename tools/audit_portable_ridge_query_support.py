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
"""
import argparse
import json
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


def audit(artifact, report, train, queries, *, train_sha256, owner_map=None):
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
    observed_support = []
    owners = {} if partition is None else owner_map["device_to_physical_owner"]
    groups = None if partition is None else owner_map.get("physical_owner_to_process_group")
    ranges, query_outcomes = [], {key: [] for key in sorted(frozen)}
    for i, (grid, model, recorded) in enumerate(
        zip(artifact["grid"], weights, report["models"], strict=True)
    ):
        observed = []
        donating_owners = set()
        for key, (x, y) in training.items():
            if y[i] is not None:
                observed.append(x)
                if partition is not None:
                    donating_owners.add(owners[key])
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
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("artifact", "report", "train", "queries")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--physical-owner-map", type=Path)
    parser.add_argument("--expected-physical-owner-map-sha256")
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
        result = {**audit(*docs, train_sha256=pins["train_sha256"], owner_map=scope), **pins}
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"portable Ridge range audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
