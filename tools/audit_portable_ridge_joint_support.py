#!/usr/bin/env python3
"""Audit exact two-feature convex support of portable Ridge queries.

The support set at each fitted coordinate is the convex hull of training
device pairs whose target at that coordinate was observed. Inside this
projection does not establish full feature support or statistical coverage,
and even full hull membership would not certify prediction accuracy.
Optionally emit exact convex weights on at most three reported vertices
for each supported point. They certify this projection only.
With --query-boxes and its pin, additionally classify an independently
frozen closed two-feature box for each nominal query as wholly supported,
disjoint, or partially supported. Boundary contact counts as intersection.
Box schema: {"features":["X","Y"], "rows":[{"device_id":"p",
"bounds":[["0","1"],["-2","0"]]}]}; each nominal point must lie in its box.
These are projected deterministic support statements, not coverage or error.
With --simultaneous-box-support, distinguish a single query in all fitted
projected hulls from different queries satisfying each hull separately.
Unfitted coordinates are not certified, and a shared point can use
different training-device mixtures at different fitted coordinates. With
--certify-inside, emit separate convex certificates for the shared witness
at every included coordinate, even if the nominal query was outside.
With --required-coordinates and its pin, check simultaneous support only at
the independently frozen score-critical grid roster. Any required coordinate
without a fitted model yields HOLD and no projected witness. The roster is
{"coordinates":[{"branch":"up","voltage":"1/2"}]}, with exact artifact
branch/voltage spellings and no duplicates. No omitted coordinate is certified.
For automated publication, --require-common-support makes the CLI fail closed
(exit 1, retaining diagnostics) unless every frozen query has at least one
common projected point at every required coordinate. This is not an
entire-box or full-feature support guarantee. Report-only mode remains exit 0
for well-formed diagnostics, including HOLD or no intersection.
With --common-evidence and its pin, replay a single offered witness instead of
running the simultaneous search. Supply device_id, projected_witness and
projected_witness_certificates from a positive result without its status.
The verifier rebuilds the observed training projections from the frozen
inputs, checks the exact weights and roster, and proves existence only:
it does not validate an entire-box, disjointness, or coverage claim.
With --audit-owner-deletion and a separately SHA-pinned complete physical
owner map, hold the nominal query fixed and remove all observed donor rows
of each declared owner in turn. Positive certificates identify actual
remaining rows and negative certificates strictly separate the point from all
remaining rows (or record empty support). This does not refit the model, use
an uncertain query box, or assert statistical stability.
Opt-in --audit-owner-pair-deletion includes the singleton audit and checks
each pair of distinct observed physical owners only when the original
and every single-owner omission support the nominal projected point.
A failing pair is then an inclusion-minimal removal set for this point.
"""
import argparse
from itertools import combinations, product
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_portable_ridge_query_support import audit as audit_marginal
    from .predict_curve_from_saved_ridge import fields, items, pinned, query_number, saved_number
    from .predict_curve_masked_ridge import _rows
else:
    from audit_portable_ridge_query_support import audit as audit_marginal
    from predict_curve_from_saved_ridge import fields, items, pinned, query_number, saved_number
    from predict_curve_masked_ridge import _rows

MAX_EDGE_CHECKS = 250_000


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b, q):
    dx, dy = sub(b, a)
    qx, qy = sub(q, a)
    return dx * qy - dy * qx


def convex_hull(points):
    """Return unique CCW extreme points, or one/two degenerate endpoints."""
    points = sorted(set(points))
    if len(points) < 2:
        return points

    def half(values):
        result = []
        for p in values:
            while len(result) > 1 and cross(result[-2], result[-1], p) <= 0:
                result.pop()
            result.append(p)
        return result

    return half(points)[:-1] + half(reversed(points))[:-1]


def separator(hull, q):
    """Return (normal, upper bound) for a strict separating halfspace."""
    if len(hull) == 1:
        a = hull[0]
        return (sub(q, a), dot(sub(q, a), a)) if q != a else None
    if len(hull) == 2:
        a, b = hull
        dx, dy = v = sub(b, a)
        perp = (-dy, dx)
        h = dot(perp, sub(q, a))
        if h:
            normal = perp if h > 0 else (dy, -dx)
            return normal, dot(normal, a)
        t = dot(v, sub(q, a))
        if t < 0:
            normal = (-dx, -dy)
            return normal, dot(normal, a)
        if t > dot(v, v):
            return v, dot(v, b)
        return None
    for a, b in zip(hull, hull[1:] + hull[:1], strict=True):
        if cross(a, b, q) < 0:
            dx, dy = sub(b, a)
            normal = dy, -dx
            return normal, dot(normal, a)
    return None


def convex_certificate(hull, q):
    """Represent a known supported point using the exact CCW fan."""
    a = hull[0]
    if len(hull) == 1:
        indices, weights = (0,), (Fraction(1),)
    elif len(hull) == 2:
        b = hull[1]
        axis = 0 if a[0] != b[0] else 1
        t = Fraction(q[axis] - a[axis], b[axis] - a[axis])
        indices, weights = (0, 1), (1 - t, t)
    else:
        for i in range(1, len(hull) - 1):
            b, c = hull[i:i + 2]
            area = cross(a, b, c)
            t = Fraction(cross(a, q, c), area)
            u = Fraction(cross(a, b, q), area)
            if t >= 0 and u >= 0 and t + u <= 1:
                indices, weights = (0, i, i + 1), (1 - t - u, t, u)
                break
        else:
            raise ValueError("could not certify projected hull membership")
    if (min(weights) < 0 or sum(weights) != 1 or
            any(sum(w * hull[i][k] for i, w in zip(indices, weights, strict=True)) != q[k]
                for k in range(2))):
        raise ValueError("invalid projected membership certificate")
    return [{"vertex_index": i, "weight": str(w)}
            for i, w in zip(indices, weights, strict=True) if w]



def query_box_status(hull, spans, axes):
    """Exact planar separating-axis test, including segments and points."""
    corners = tuple(product(*spans))
    if all(separator(hull, c) is None for c in corners):
        return "ENTIRE_BOX_INSIDE_PROJECTED_HULL"
    # Include X/Y axes of the box plus the outward normals of hull faces.
    if any(hi < a or lo > b for (lo, hi), (a, b) in zip(spans, axes, strict=True)):
        return "BOX_DISJOINT_FROM_PROJECTED_HULL"
    edges = zip(hull, hull[1:] + hull[:1], strict=True) if len(hull) > 1 else ()
    for a, b in edges:
        dx, dy = sub(b, a)
        normal = dy, -dx
        low = sum(n * (lo if n >= 0 else hi)
                  for n, (lo, hi) in zip(normal, spans, strict=True))
        if low > dot(normal, a):
            return "BOX_DISJOINT_FROM_PROJECTED_HULL"
    return "BOX_PARTLY_INSIDE_PROJECTED_HULL"


def halfspaces(hull):
    """Represent a nonempty convex hull, including degenerate segments."""
    if len(hull) == 1:
        (x, y), = hull
        return [((1, 0), x), ((-1, 0), -x), ((0, 1), y), ((0, -1), -y)]
    if len(hull) == 2:
        a, b = hull
        dx, dy = sub(b, a)
        normals = ((dy, -dx), (-dy, dx), (-dx, -dy), (dx, dy))
        return [(n, dot(n, p)) for n, p in zip(normals, (a, a, a, b), strict=True)]
    return [((dy, -dx), dot((dy, -dx), a))
            for a, b in zip(hull, hull[1:] + hull[:1], strict=True)
            for dx, dy in [sub(b, a)]]


def clip_closed(polygon, normal, limit):
    """Clip a cyclic polygon, segment or point without losing tangencies."""
    out = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        da, db = dot(normal, a) - limit, dot(normal, b) - limit
        if (da < 0 < db) or (db < 0 < da):
            w = Fraction(da, da - db)
            point = tuple(x + w * (y - x) for x, y in zip(a, b, strict=True))
            if not out or point != out[-1]:
                out.append(point)
        if db <= 0 and (not out or b != out[-1]):
            out.append(b)
    if len(out) > 1 and out[-1] == out[0]:
        out.pop()
    return out


def simultaneous_box_status(spans, constraints, checks):
    if not constraints:
        return {"status": "HOLD_NO_FITTED_MODEL"}
    region = convex_hull(product(*spans))
    entire = all(c.get("query_box_status") == "ENTIRE_BOX_INSIDE_PROJECTED_HULL"
                 for c in checks if c["status"] != "NO_FITTED_MODEL")
    if not entire:
        for normal, limit in constraints:
            region = clip_closed(region, normal, limit)
            if not region:
                return {"status": "NO_COMMON_POINT_IN_PROJECTED_HULLS"}
    return {"status": ("ENTIRE_BOX_IN_ALL_FITTED_PROJECTED_HULLS" if entire
                       else "SOME_COMMON_POINT_IN_FITTED_PROJECTED_HULLS"),
            "projected_witness": list(map(str, min(region)))}


def read_query_boxes(doc, pair, frozen):
    fields(doc, {"features", "rows"})
    if doc["features"] != list(pair):
        raise ValueError("query boxes do not match projected feature order")
    found = {}
    for row in items(doc["rows"], len(frozen), len(frozen)):
        fields(row, {"device_id", "bounds"})
        key = row["device_id"]
        if type(key) is not str or key not in frozen or key in found:
            raise ValueError("query box device missing, foreign or duplicated")
        spans = tuple(tuple(map(query_number, items(x, 2, 2)))
                      for x in items(row["bounds"], 2, 2))
        if any(not lo <= value <= hi for (lo, hi), value in zip(spans, frozen[key], strict=True)):
            raise ValueError("query box must contain its nominal projection")
        found[key] = spans
    return found


def required_indices(doc, grid):
    fields(doc, {"coordinates"})
    lookup = {(c["branch"], c["voltage"]): i for i, c in enumerate(grid)}
    found = set()
    for row in items(doc["coordinates"], 1, len(grid)):
        fields(row, {"branch", "voltage"})
        key = row["branch"], row["voltage"]
        if any(type(v) is not str for v in key) or key not in lookup:
            raise ValueError("required coordinate must match the exact artifact branch and voltage")
        index = lookup[key]
        if index in found:
            raise ValueError("duplicate required coordinate")
        found.add(index)
    return sorted(found)


def support_inputs(artifact, train, queries, pair, query_boxes):
    names = queries["features"]
    if (len(pair) != 2 or pair[0] == pair[1]
            or any(name not in names for name in pair)):
        raise ValueError("choose two distinct artifact feature names")
    column = [names.index(name) for name in pair]
    m, p = len(artifact["grid"]), len(names)
    training = _rows(train, p, m, [1] * p, True)
    observed = {device: (tuple(x[i] for i in column), y)
                for device, (x, y) in training.items()}
    frozen = {row["device_id"]: tuple(query_number(row["x"][i]) for i in column)
              for row in queries["rows"]}
    spans_by_query = None if query_boxes is None else read_query_boxes(query_boxes, pair, frozen)
    return observed, frozen, spans_by_query


def replay_common_evidence(artifact, report, train, queries, *, pair, train_sha256,
                           query_boxes, evidence, required_coordinates=None):
    """Verify existence from a supplied proof, with no clipping or new proof."""
    if query_boxes is None:
        raise ValueError("common evidence requires frozen query boxes")
    fields(evidence, {"device_id", "projected_witness", "projected_witness_certificates"})
    marginal = audit_marginal(artifact, report, train, queries, train_sha256=train_sha256)
    observed, frozen, spans = support_inputs(artifact, train, queries, pair, query_boxes)
    device = evidence["device_id"]
    if type(device) is not str or device not in frozen:
        raise ValueError("common evidence device absent from frozen queries")
    point = tuple(map(saved_number, items(evidence["projected_witness"], 2, 2)))
    if any(not lo <= x <= hi for x, (lo, hi) in zip(point, spans[device], strict=True)):
        raise ValueError("common evidence point outside frozen query box")
    fitted = {i for i, c in enumerate(marginal["coordinates"]) if c["status"] == "FITTED"}
    required = (sorted(fitted) if required_coordinates is None
                else required_indices(required_coordinates, artifact["grid"]))
    if not required or not fitted.issuperset(required):
        raise ValueError("common evidence requires every included coordinate to be fitted")
    certs = items(evidence["projected_witness_certificates"], len(required), len(required))
    expected, found = set(required), set()
    for cert in certs:
        fields(cert, {"coordinate_index", "convex_certificate"})
        index = cert["coordinate_index"]
        if type(index) is not int or index not in expected or index in found:
            raise ValueError("common evidence coordinate is duplicate or not in the projected roster")
        found.add(index)
        hull = convex_hull(x for x, y in observed.values() if y[index] is not None)
        weighted, used = [], set()
        for term in items(cert["convex_certificate"], 1, min(3, len(hull))):
            fields(term, {"vertex_index", "weight"})
            vertex = term["vertex_index"]
            if type(vertex) is not int or not 0 <= vertex < len(hull) or vertex in used:
                raise ValueError("invalid common evidence vertex index")
            used.add(vertex)
            w = saved_number(term["weight"])
            if not 0 < w <= 1:
                raise ValueError("invalid common evidence weight")
            weighted.append((hull[vertex], w))
        if sum(w for _, w in weighted) != 1 or any(
                sum(v[axis] * w for v, w in weighted) != point[axis] for axis in range(2)):
            raise ValueError("common evidence does not reconstruct the shared witness")
    return {"scope": "COMMON_PROJECTED_POINT_ONLY", "status": "COMMON_PROJECTED_POINT_VERIFIED",
            "device_id": device, "features": list(pair), "coordinate_indices": required,
            "projected_witness": list(map(str, point))}


def build_owner_hull(donors, removal):
    representative = {}
    for key, owner, x in donors:
        if owner not in removal and (x not in representative or key < representative[x]):
            representative[x] = key
    return convex_hull(representative), representative


def owner_hull_plans(observed, owner_map, hulls, query_count, pair_deletions=False):
    """Build scenario hulls under a bounded total sorting/output budget."""
    owner_labels = owner_map["device_to_physical_owner"]
    plans, pair_plans, work = [], [], 0
    for i, hull in enumerate(hulls):
        if hull is None:
            plans.append(None)
            pair_plans.append(None)
            continue
        donors = [(key, owner_labels[key], x) for key,(x,y) in observed.items()
                  if y[i] is not None]
        owners = sorted({owner for _,owner,_ in donors})
        n = len(donors)
        pair_count = len(owners)*(len(owners)-1)//2 if pair_deletions else 0
        # Charge before allocating/sorting, including conservative worst-case
        # searches for every query even if some are ineligible for pairs.
        work += n * (len(owners)+pair_count) * (1+n.bit_length()+2*query_count)
        if work > MAX_EDGE_CHECKS:
            raise ValueError("projected owner-deletion work limit exceeded")

        plans.append([(owner,*build_owner_hull(donors,(owner,))) for owner in owners])
        pair_plans.append((owners,donors) if pair_deletions else None)
    return plans, pair_plans


def owner_scenario(q, hull, representatives, owner_labels):
    if not hull:
        return {"status":"NO_SURVIVING_OBSERVED_DONORS"}
    evidence = separator(hull,q)
    if evidence is None:
        return {"status":"INSIDE_SURVIVING_PROJECTED_HULL", "donor_certificate":[
            {"device_id":donor, "physical_owner":owner_labels[donor], "weight":term["weight"]}
            for term in convex_certificate(hull,q)
            for donor in [representatives[hull[term["vertex_index"]]]]]}
    normal, limit = evidence
    value = dot(normal,q)
    return {"status":"OUTSIDE_SURVIVING_PROJECTED_HULL",
            "witness":{"normal":list(map(str,normal)), "training_max":str(limit),
                       "query_value":str(value), "strict_gap":str(value-limit)}}


def owner_hull_result(plan, q, owner_labels, original_inside):
    if plan is None:
        return {"status":"NO_FITTED_MODEL", "scenarios":None}
    cases = [{"removed_owner":owner, **owner_scenario(q,hull,representatives,owner_labels)}
             for owner,hull,representatives in plan]
    failing = [c["removed_owner"] for c in cases if
               c["status"] != "INSIDE_SURVIVING_PROJECTED_HULL"]
    return {"status":("ALREADY_OUTSIDE_PROJECTED_HULL" if not original_inside else
                      "OWNER_DEPENDENT_PROJECTED_MEMBERSHIP" if failing else
                      "SURVIVES_EVERY_SINGLE_DECLARED_DONOR_OWNER_DELETION"),
            "necessary_owners_for_projected_membership":failing if original_inside else None,
            "scenarios":cases}


def owner_pair_hull_result(plan, q, owner_labels, singleton, pair_cache, coordinate):
    if singleton["status"] != "SURVIVES_EVERY_SINGLE_DECLARED_DONOR_OWNER_DELETION":
        return {"status":"NOT_ASSESSED_BASELINE_OR_SINGLE_DELETION_DID_NOT_PASS"
                if plan is not None else "NO_FITTED_MODEL",
                "minimal_failing_pairs":None, "scenarios":None}
    owners,donors = plan
    if len(owners) < 2:
        return {"status":"NO_DISTINCT_DONOR_OWNER_PAIRS",
                "minimal_failing_pairs":None, "scenarios":[]}
    # Pair hulls are shared across queries, but never built when no query
    # at this coordinate meets the original and all-singleton predicate.
    if coordinate not in pair_cache:
        pair_cache[coordinate] = [(pair,*build_owner_hull(donors,pair))
                                  for pair in combinations(owners,2)]
    cases = [{"removed_owners":list(pair), **owner_scenario(q,hull,representatives,owner_labels)}
             for pair,hull,representatives in pair_cache[coordinate]]
    failing = [c["removed_owners"] for c in cases if
               c["status"] != "INSIDE_SURVIVING_PROJECTED_HULL"]
    return {"status":"PAIR_DEPENDENT_PROJECTED_MEMBERSHIP" if failing else
                     "SURVIVES_EVERY_PAIR_OF_DECLARED_DONOR_OWNER_DELETIONS",
            "minimal_failing_pairs":failing, "scenarios":cases}


def audit(artifact, report, train, queries, *, pair, train_sha256, certify_inside=False,
          query_boxes=None, simultaneous_box_support=False, required_coordinates=None,
          owner_map=None, audit_owner_deletion=False, audit_owner_pair_deletion=False):
    if type(audit_owner_deletion) is not bool or type(audit_owner_pair_deletion) is not bool:
        raise ValueError("expected boolean projected owner-deletion flag")
    audit_owner_deletion = audit_owner_deletion or audit_owner_pair_deletion
    if audit_owner_deletion and owner_map is None:
        raise ValueError("projected owner-deletion requires a pinned physical owner map")
    if required_coordinates is not None and not simultaneous_box_support:
        raise ValueError("required coordinates require simultaneous box support")
    if simultaneous_box_support and query_boxes is None:
        raise ValueError("simultaneous box support requires pinned query boxes")
    # Reuse the established pin, artifact, train mask, schema, identity and
    # work-limit checks instead of accepting separately supplied hull vertices.
    marginal = audit_marginal(artifact, report, train, queries, train_sha256=train_sha256,
                              owner_map=owner_map)
    required = (None if required_coordinates is None
                else required_indices(required_coordinates, artifact["grid"]))
    observed, frozen, spans_by_query = support_inputs(artifact, train, queries, pair, query_boxes)
    m = len(artifact["grid"])
    coords, hulls, boxes = [], [], []
    for i, c in enumerate(marginal["coordinates"]):
        hull = (convex_hull(x for x, y in observed.values() if y[i] is not None)
                if c["status"] == "FITTED" else None)
        hulls.append(hull)
        boxes.append(None if hull is None else [(min(x), max(x)) for x in zip(*hull)])
        coords.append({"branch": c["branch"], "voltage": c["voltage"],
                       "observed_devices": c["observed_devices"], "status": c["status"],
                       "dimension": None if hull is None else min(len(hull) - 1, 2),
                       "vertices": None if hull is None else [[str(t) for t in v] for v in hull]})
    edge_checks = sum(max(1, len(hull or ())) for hull in hulls)
    if certify_inside:
        edge_checks += sum(max(1, len(hull) - 2) for hull in hulls if hull is not None)
    if spans_by_query is not None:
        edge_checks += 7 * sum(max(1, len(hull)) for hull in hulls if hull is not None)
    constraints = []
    missing = [] if required is None else [i for i in required if hulls[i] is None]
    support_indices = range(m) if required is None else required
    if simultaneous_box_support and not missing:
        constraints = [c for i in support_indices if hulls[i] is not None
                       for c in halfspaces(hulls[i])]
        # A nonempty convex intersection gains at most one vertex per cut.
        n = len(constraints)
        edge_checks += 2 * (4 * n + n * (n - 1) // 2)
        if certify_inside:
            edge_checks += sum(max(1, len(hulls[i]) - 2) for i in support_indices
                               if hulls[i] is not None)
    if len(frozen) * edge_checks > MAX_EDGE_CHECKS:
        raise ValueError("joint support edge comparison work limit exceeded")

    plans,pair_plans = ((None,None) if not audit_owner_deletion else
        owner_hull_plans(observed,owner_map,hulls,len(frozen),audit_owner_pair_deletion))
    outcomes = []
    pair_cache = {}
    for key in sorted(frozen):
        q = frozen[key]
        checks = []
        for i, hull in enumerate(hulls):
            item = {"coordinate_index": i}
            if hull is None:
                checks.append({**item, "status": "NO_FITTED_MODEL"})
                continue
            if spans_by_query is not None:
                item["query_box_status"] = query_box_status(hull, spans_by_query[key], boxes[i])
            evidence = separator(hull, q)
            if evidence is None:
                item["status"] = "INSIDE_PROJECTED_HULL"
                if certify_inside:
                    item["convex_certificate"] = convex_certificate(hull, q)
                checks.append(item)
                continue
            normal, limit = evidence
            projected = dot(normal, q)
            in_box = all(lo <= t <= hi for (lo, hi), t in zip(boxes[i], q, strict=True))
            checks.append({**item, "status": "OUTSIDE_PROJECTED_HULL",
                           "inside_projected_marginal_box": in_box,
                           "witness": {"normal": list(map(str, normal)),
                                       "training_max": str(limit), "query_value": str(projected),
                                       "strict_gap": str(projected - limit)}})
        statuses = {row["status"] for row in checks}
        status = ("OUTSIDE_AT_LEAST_ONE_PROJECTED_HULL"
                  if "OUTSIDE_PROJECTED_HULL" in statuses else
                  "INSIDE_PROJECTED_HULLS_FOR_FITTED_COORDINATES"
                  if "INSIDE_PROJECTED_HULL" in statuses else "HOLD_NO_FITTED_MODEL")
        row = {"device_id": key, "status": status, "coordinates": checks}
        if plans is not None:
            row["nominal_projected_owner_deletion"] = [
                {"coordinate_index":i, **owner_hull_result(
                    plans[i],q,owner_map["device_to_physical_owner"],
                    check["status"] == "INSIDE_PROJECTED_HULL")}
                for i,check in enumerate(checks)]
        if audit_owner_pair_deletion:
            row["nominal_projected_owner_pair_deletion"] = [
                {"coordinate_index":i, **owner_pair_hull_result(
                    pair_plans[i],q,owner_map["device_to_physical_owner"],single,pair_cache,i)}
                for i,single in enumerate(row["nominal_projected_owner_deletion"])]
        if spans_by_query is not None:
            row["query_box_bounds"] = [list(map(str, s)) for s in spans_by_query[key]]
        if simultaneous_box_support:
            if missing:
                joint = {"status": "HOLD_REQUIRED_COORDINATE_WITHOUT_FITTED_MODEL"}
            else:
                joint = simultaneous_box_status(
                    spans_by_query[key], constraints, [checks[i] for i in support_indices])
                if required is not None:
                    joint["status"] = {
                        "ENTIRE_BOX_IN_ALL_FITTED_PROJECTED_HULLS": "ENTIRE_BOX_IN_ALL_REQUIRED_PROJECTED_HULLS",
                        "SOME_COMMON_POINT_IN_FITTED_PROJECTED_HULLS": "SOME_COMMON_POINT_IN_REQUIRED_PROJECTED_HULLS",
                        "NO_COMMON_POINT_IN_PROJECTED_HULLS": "NO_COMMON_POINT_IN_REQUIRED_PROJECTED_HULLS",
                    }[joint["status"]]
            if certify_inside and "projected_witness" in joint:
                point = tuple(map(Fraction, joint["projected_witness"]))
                if any(not lo <= v <= hi for v, (lo, hi) in
                       zip(point, spans_by_query[key], strict=True)):
                    raise ValueError("projected witness outside the frozen query box")
                joint["projected_witness_certificates"] = [
                    {"coordinate_index": i, "convex_certificate": convex_certificate(hulls[i], point)}
                    for i in support_indices if hulls[i] is not None
                ]
            row["simultaneous_projected_box_support"] = joint
        outcomes.append(row)
    result = {"scope": "PORTABLE_MASKED_RIDGE_TWO_FEATURE_HULL_NOT_FULL_SUPPORT",
              "features": list(pair), "fitted_coordinates": marginal["fitted_coordinates"],
              "coordinates": coords, "queries": outcomes}
    if owner_map is not None:
        result["physical_owner_partition"] = marginal["physical_owner_partition"]
    if required is not None:
        result["required_coordinate_indices"] = required
        result["missing_required_fitted_coordinate_indices"] = missing
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("artifact", "report", "train", "queries")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--features", nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--certify-inside", action="store_true")
    parser.add_argument("--query-boxes", type=Path)
    parser.add_argument("--expected-query-boxes-sha256")
    parser.add_argument("--simultaneous-box-support", action="store_true")
    parser.add_argument("--require-common-support", action="store_true")
    parser.add_argument("--required-coordinates", type=Path)
    parser.add_argument("--expected-required-coordinates-sha256")
    parser.add_argument("--common-evidence", type=Path)
    parser.add_argument("--expected-common-evidence-sha256")
    parser.add_argument("--physical-owner-map",type=Path)
    parser.add_argument("--expected-physical-owner-map-sha256")
    parser.add_argument("--audit-owner-deletion",action="store_true")
    parser.add_argument("--audit-owner-pair-deletion",action="store_true")
    args = parser.parse_args(argv)
    if (args.physical_owner_map is None) != (args.expected_physical_owner_map_sha256 is None):
        parser.error("physical owner map and its SHA-256 must be supplied together")
    if (args.audit_owner_deletion or args.audit_owner_pair_deletion) and args.physical_owner_map is None:
        parser.error("projected owner deletion requires pinned physical owner map")
    if args.common_evidence is not None and args.physical_owner_map is not None:
        parser.error("common evidence replay does not assess owner deletion")
    if args.require_common_support and (not args.simultaneous_box_support
                                        or args.required_coordinates is None):
        parser.error("--require-common-support requires simultaneous support and a required coordinate roster")
    if (args.common_evidence is None) != (args.expected_common_evidence_sha256 is None):
        parser.error("--common-evidence and --expected-common-evidence-sha256 require each other")
    if args.common_evidence is not None and (args.certify_inside or args.simultaneous_box_support):
        parser.error("--common-evidence replaces simultaneous search and certification")
    if args.common_evidence is not None and args.query_boxes is None:
        parser.error("--common-evidence requires --query-boxes")
    if (args.required_coordinates is None) != (args.expected_required_coordinates_sha256 is None):
        parser.error("--required-coordinates and --expected-required-coordinates-sha256 require each other")
    if (args.required_coordinates is not None and not args.simultaneous_box_support
            and args.common_evidence is None):
        parser.error("--required-coordinates requires simultaneous search or common evidence replay")
    if args.simultaneous_box_support and args.query_boxes is None:
        parser.error("--simultaneous-box-support requires --query-boxes")
    if (args.query_boxes is None) != (args.expected_query_boxes_sha256 is None):
        parser.error("--query-boxes and --expected-query-boxes-sha256 require each other")
    pins = {name + "_sha256": getattr(args, "expected_" + name + "_sha256") for name in names}
    try:
        docs = [pinned(getattr(args, name), pins[name + "_sha256"]) for name in names]
        owner_doc = None
        if args.physical_owner_map is not None:
            pins["physical_owner_map_sha256"] = args.expected_physical_owner_map_sha256
            owner_doc = pinned(args.physical_owner_map,pins["physical_owner_map_sha256"])
            if owner_doc is None:
                raise ValueError("physical owner map cannot be null")
        box_doc = None
        if args.query_boxes is not None:
            pins["query_boxes_sha256"] = args.expected_query_boxes_sha256
            box_doc = pinned(args.query_boxes, pins["query_boxes_sha256"])
            if box_doc is None:
                raise ValueError("query box document cannot be null")
        required_doc = None
        if args.required_coordinates is not None:
            pins["required_coordinates_sha256"] = args.expected_required_coordinates_sha256
            required_doc = pinned(args.required_coordinates, pins["required_coordinates_sha256"])
            if required_doc is None:
                raise ValueError("required coordinate roster cannot be null")
        if args.common_evidence is None:
            result = audit(*docs, pair=args.features, train_sha256=pins["train_sha256"],
                           certify_inside=args.certify_inside, query_boxes=box_doc,
                           simultaneous_box_support=args.simultaneous_box_support,
                           required_coordinates=required_doc, owner_map=owner_doc,
                           audit_owner_deletion=args.audit_owner_deletion,
                           audit_owner_pair_deletion=args.audit_owner_pair_deletion)
        else:
            pins["common_evidence_sha256"] = args.expected_common_evidence_sha256
            evidence = pinned(args.common_evidence, pins["common_evidence_sha256"])
            result = replay_common_evidence(*docs, pair=args.features, train_sha256=pins["train_sha256"],
                                            query_boxes=box_doc, required_coordinates=required_doc,
                                            evidence=evidence)
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"portable Ridge joint audit unavailable: {exc}\n")
    gate_exit = 0
    if args.require_common_support:
        qualifying = {"ENTIRE_BOX_IN_ALL_REQUIRED_PROJECTED_HULLS",
                      "SOME_COMMON_POINT_IN_REQUIRED_PROJECTED_HULLS"}
        blocked = [row["device_id"] for row in result["queries"]
                   if row["simultaneous_projected_box_support"]["status"] not in qualifying]
        result["required_common_support_gate"] = {
            "status": "HOLD" if blocked else "PASS",
            "scope": "EXISTENCE_FOR_EVERY_FROZEN_QUERY_AT_REQUIRED_PROJECTED_COORDINATES_ONLY",
            "checked_query_count": len(result["queries"]),
            "blocked_device_ids": blocked,
        }
        gate_exit = int(bool(blocked))
    print(json.dumps({**result, **pins}, sort_keys=True, separators=(",", ":")))
    return gate_exit


if __name__ == "__main__":
    raise SystemExit(main())
