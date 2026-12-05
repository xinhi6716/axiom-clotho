#!/usr/bin/env python3
"""Audit exact two-feature convex support of portable Ridge queries.

The support set at each fitted coordinate is the convex hull of training
device pairs whose target at that coordinate was observed. Inside this
projection does not establish full feature support or statistical coverage,
and even full hull membership would not certify prediction accuracy.
Optionally emit exact convex weights on at most three reported vertices
for each supported point. They certify this projection only.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_portable_ridge_query_support import audit as audit_marginal
    from .predict_curve_from_saved_ridge import pinned, query_number
    from .predict_curve_masked_ridge import _rows
else:
    from audit_portable_ridge_query_support import audit as audit_marginal
    from predict_curve_from_saved_ridge import pinned, query_number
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



def audit(artifact, report, train, queries, *, pair, train_sha256, certify_inside=False):
    # Reuse the established pin, artifact, train mask, schema, identity and
    # work-limit checks instead of accepting separately supplied hull vertices.
    marginal = audit_marginal(artifact, report, train, queries, train_sha256=train_sha256)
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
    if len(frozen) * edge_checks > MAX_EDGE_CHECKS:
        raise ValueError("joint support edge comparison work limit exceeded")

    outcomes = []
    for key in sorted(frozen):
        q = frozen[key]
        checks = []
        for i, hull in enumerate(hulls):
            item = {"coordinate_index": i}
            if hull is None:
                checks.append({**item, "status": "NO_FITTED_MODEL"})
                continue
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
        outcomes.append({"device_id": key, "status": status, "coordinates": checks})
    return {"scope": "PORTABLE_MASKED_RIDGE_TWO_FEATURE_HULL_NOT_FULL_SUPPORT",
            "features": list(pair), "fitted_coordinates": marginal["fitted_coordinates"],
            "coordinates": coords, "queries": outcomes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("artifact", "report", "train", "queries")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    parser.add_argument("--features", nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--certify-inside", action="store_true")
    args = parser.parse_args(argv)
    pins = {name + "_sha256": getattr(args, "expected_" + name + "_sha256") for name in names}
    try:
        docs = [pinned(getattr(args, name), pins[name + "_sha256"]) for name in names]
        result = audit(*docs, pair=args.features, train_sha256=pins["train_sha256"],
                       certify_inside=args.certify_inside)
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"portable Ridge joint audit unavailable: {exc}\n")
    print(json.dumps({**result, **pins}, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
