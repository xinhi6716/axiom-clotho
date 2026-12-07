import copy
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.audit_portable_ridge_joint_support import audit, convex_certificate, convex_hull, halfspaces, query_box_status, replay_common_evidence, separator, simultaneous_box_status
from tools.predict_curve_from_saved_ridge import export
from tools.predict_curve_masked_ridge import predict
from test_audit_portable_ridge_query_support import data, encode, pin


def inside_simplex(points, q):
    if q in points:
        return True
    for a, b in combinations(points, 2):
        axis = 0 if a[0] != b[0] else 1
        t = Fraction(q[axis] - a[axis], b[axis] - a[axis])
        if 0 <= t <= 1 and all(v + t * (w - v) == x for v, w, x in zip(a, b, q)):
            return True
    for a, b, c in combinations(points, 3):
        x1, y1 = b[0] - a[0], b[1] - a[1]
        x2, y2 = c[0] - a[0], c[1] - a[1]
        det = x1 * y2 - x2 * y1
        if det:
            x, y = q[0] - a[0], q[1] - a[1]
            t, s = Fraction(x*y2-y*x2, det), Fraction(x1*y-y1*x, det)
            if t >= 0 and s >= 0 and t+s <= 1:
                return True
    return False


class JointRidgeTests(unittest.TestCase):
    def run_audit(self, docs, pair=("power", "temperature"), **kwargs):
        return audit(*docs, train_sha256=pin(docs[2]), pair=pair, **kwargs)

    def test_per_coordinate_mask_and_one_point_of_different_status(self):
        artifact, report, train, queries = data()
        queries["rows"] = [
            {"device_id": "half", "x": ["1/2", "1/2"]},
            {"device_id": "sneaky", "x": [0, 2]},
        ]
        r = self.run_audit((artifact, report, train, queries))
        self.assertEqual([x["dimension"] for x in r["coordinates"]], [1, 1, None])
        self.assertEqual([x["observed_devices"] for x in r["coordinates"]], [2, 2, 1])
        self.assertEqual(r["coordinates"][0]["vertices"], [["0", "0"], ["2", "2"]])
        self.assertEqual(r["coordinates"][1]["vertices"], [["2", "2"], ["4", "4"]])
        half, sneaky = r["queries"]
        self.assertEqual(half["coordinates"][0]["status"], "INSIDE_PROJECTED_HULL")
        self.assertFalse(half["coordinates"][1]["inside_projected_marginal_box"])
        self.assertEqual(half["coordinates"][2]["status"], "NO_FITTED_MODEL")
        self.assertTrue(sneaky["coordinates"][0]["inside_projected_marginal_box"])
        self.assertEqual(sneaky["coordinates"][0]["witness"], {
            "normal": ["-2", "2"], "training_max": "0", "query_value": "4", "strict_gap": "4",
        })
        reversed_result = self.run_audit((artifact, report, train, queries), ("temperature", "power"))
        self.assertEqual(reversed_result["queries"][1]["coordinates"][0]["witness"]["normal"], ["2", "-2"])

    def test_owner_deletion_replays_physical_rows_and_exact_2d_geometry(self):
        plan = {
            "features":[{"name":"power","scale":3},{"name":"temperature","scale":2}],
            "grid":[{"branch":"up","voltage":i} for i in range(3)],
            "alpha":1, "min_devices":2,
        }
        # Q=(0,0) passes both surviving marginal intervals after P's
        # deletion, but lies strictly outside the projected triangle.
        donors = [
            ("A", "P", (0,0), [0,0,None]),
            ("Alias", "P", (0,0), [1,1,None]),
            ("B", "B", (-1,2), [0,None,None]),
            ("C", "C", (2,-1), [1,1,None]),
            ("D", "D", (3,3), [2,None,None]),
            ("Dup", "C", (2,-1), [1,None,None]),
            ("Unused", "U", (0,0), [None,None,None]),
        ]
        train = {"rows":[{"device_id":key,"x":list(x),"y":y} for key,_,x,y in donors]}
        predict_queries = {"rows":[{"device_id":"test","x":[0,0]}]}
        report = {**predict(plan, train, predict_queries), "plan_sha256":pin(plan),
                  "train_sha256":pin(train), "queries_sha256":pin(predict_queries)}
        roster = [(f"q{i}",(x,y)) for i,(x,y) in enumerate(product(range(-1,4),repeat=2))]
        queries = {"features":["power","temperature"], "rows":[
            {"device_id":k,"x":list(x)} for k,x in roster]}
        owners = {"device_to_physical_owner":{
            **{key:owner for key,owner,_,_ in donors}, **{key:key for key,_ in roster}}}
        docs = (export(report), report, train, queries)
        result = self.run_audit(docs,owner_map=owners,audit_owner_deletion=True)
        for row in result["queries"]:
            q = dict(roster)[row["device_id"]]
            for coord in row["nominal_projected_owner_deletion"]:
                i = coord["coordinate_index"]
                if i == 2:
                    self.assertEqual(coord, {"coordinate_index":2,"status":"NO_FITTED_MODEL",
                                             "scenarios":None})
                    continue
                local = [(key,owner,x) for key,owner,x,y in donors if y[i] is not None]
                self.assertEqual([x["removed_owner"] for x in coord["scenarios"]],
                                 sorted({d[1] for d in local}))
                failures = []
                for case in coord["scenarios"]:
                    removed = case["removed_owner"]
                    remaining = [(key,owner,x) for key,owner,x in local if owner != removed]
                    points = sorted({d[2] for d in remaining})
                    if inside_simplex(points,q):
                        self.assertEqual(case["status"],"INSIDE_SURVIVING_PROJECTED_HULL")
                        cert = case["donor_certificate"]
                        w = [Fraction(t["weight"]) for t in cert]
                        surviving = {key:(owner,x) for key,owner,x in remaining}
                        self.assertTrue(all(t["physical_owner"] == surviving[t["device_id"]][0]
                                            for t in cert))
                        self.assertTrue(all(t>0 for t in w))
                        self.assertEqual(sum(w),1)
                        self.assertEqual(tuple(sum(weight*surviving[t["device_id"]][1][axis]
                                                   for t,weight in zip(cert,w))
                                               for axis in range(2)),q)
                    else:
                        failures.append(removed)
                        self.assertEqual(case["status"],"OUTSIDE_SURVIVING_PROJECTED_HULL")
                        cert = case["witness"]
                        a,b = map(Fraction,cert["normal"])
                        c = Fraction(cert["training_max"])
                        self.assertEqual(c,max(a*x+b*y for x,y in points))
                        self.assertEqual(Fraction(cert["strict_gap"]),a*q[0]+b*q[1]-c)
                        self.assertGreater(Fraction(cert["strict_gap"]),0)
                inside = inside_simplex(sorted({d[2] for d in local}),q)
                self.assertEqual(coord["necessary_owners_for_projected_membership"],
                                 failures if inside else None)
                self.assertEqual(coord["status"],
                    ("ALREADY_OUTSIDE_PROJECTED_HULL" if not inside else
                     "OWNER_DEPENDENT_PROJECTED_MEMBERSHIP" if failures else
                     "SURVIVES_EVERY_SINGLE_DECLARED_DONOR_OWNER_DELETION"))
            if q == (0,0):
                self.assertEqual(row["nominal_projected_owner_deletion"][0]
                                     ["necessary_owners_for_projected_membership"],["P"])
        with patch("tools.audit_portable_ridge_joint_support.MAX_EDGE_CHECKS",200):
            with self.assertRaisesRegex(ValueError,"owner-deletion work limit"):
                self.run_audit(docs,owner_map=owners,audit_owner_deletion=True)

    def test_owner_deletion_cannot_link_training_and_query_or_count_aliases(self):
        a,r,t,q = data()
        q["rows"] = [{"device_id":"Q","x":[1,1]}]
        owners = {"device_to_physical_owner":{"A":"P","B":"P","C":"S","D":"Unused","Q":"Q"}}
        result = self.run_audit((a,r,t,q),owner_map=owners,audit_owner_deletion=True)
        coord = result["queries"][0]["nominal_projected_owner_deletion"][0]
        self.assertEqual(coord["necessary_owners_for_projected_membership"],["P"])
        self.assertEqual(coord["scenarios"],
                         [{"removed_owner":"P","status":"NO_SURVIVING_OBSERVED_DONORS"}])
        with self.assertRaisesRegex(ValueError,"pinned physical owner"):
            self.run_audit((a,r,t,q),audit_owner_deletion=True)
        owners["device_to_physical_owner"]["Q"] = "P"
        with self.assertRaisesRegex(ValueError,"physical owner overlap"):
            self.run_audit((a,r,t,q),owner_map=owners,audit_owner_deletion=True)

    def test_duplicate_location_survives_removing_either_distinct_physical_owner(self):
        _,r,t,q = data()
        plan = {"features":[{"name":"power","scale":3},{"name":"temperature","scale":2}],
                "grid":[{"branch":"up","voltage":i} for i in range(3)],
                "alpha":1,"min_devices":2}
        t["rows"][0]["x"] = [2,2]
        q["rows"] = [{"device_id":"Q","x":[2,2]}]
        baseline = {"rows":[{"device_id":"Baseline","x":[0,0]}]}
        r = {**predict(plan,t,baseline),"plan_sha256":pin(plan),
             "train_sha256":pin(t),"queries_sha256":pin(baseline)}
        owners = {"device_to_physical_owner":{c:c for c in "ABCDQ"}}
        out = self.run_audit((export(r),r,t,q),owner_map=owners,audit_owner_deletion=True)
        coord = out["queries"][0]["nominal_projected_owner_deletion"][0]
        self.assertEqual(coord["status"],"SURVIVES_EVERY_SINGLE_DECLARED_DONOR_OWNER_DELETION")
        self.assertEqual(coord["necessary_owners_for_projected_membership"],[])
        self.assertEqual([c["donor_certificate"] for c in coord["scenarios"]],
                         [[{"device_id":other,"physical_owner":other,"weight":"1"}]
                          for other in "BA"])

    def test_owner_pair_minimal_certificates_against_literal_simplexes(self):
        plan = {"features":[{"name":"power","scale":3},{"name":"temperature","scale":2}],
                "grid":[{"branch":"up","voltage":i} for i in range(3)],
                "alpha":1,"min_devices":2}
        donors = [("A","P",(0,0),[0,0,None]), ("Alias","P",(0,0),[1,1,None]),
                  ("B","R",(0,0),[0,0,None]), ("C","U",(1,1),[0,None,None]),
                  ("D","V",(2,0),[0,None,None]), ("E","X",(1,-1),[0,None,None])]
        train = {"rows":[dict(device_id=k,x=list(x),y=y) for k,o,x,y in donors]}
        baseline = {"rows":[dict(device_id="base",x=[0,0])]}
        report = {**predict(plan,train,baseline), "plan_sha256":pin(plan),
                  "train_sha256":pin(train), "queries_sha256":pin(baseline)}
        locations = list(product(range(-1,4),repeat=2))
        queries = {"features":["power","temperature"],"rows":[
            dict(device_id=f"Q{j}",x=list(q)) for j,q in enumerate(locations)]}
        owner_map = {"device_to_physical_owner":{
            **{k:o for k,o,x,y in donors}, **{f"Q{j}":f"Q{j}" for j in range(len(locations))}}}
        docs = export(report),report,train,queries
        result = self.run_audit(docs,owner_map=owner_map,audit_owner_pair_deletion=True)
        for row in result["queries"]:
            q = locations[int(row["device_id"][1:])]
            for i,pair_result in enumerate(row["nominal_projected_owner_pair_deletion"]):
                source = [(k,o,x) for k,o,x,y in donors if y[i] is not None]
                local_owners = sorted({o for k,o,x in source})
                points = sorted({x for k,o,x in source})
                if i == 2:
                    self.assertEqual(pair_result["status"],"NO_FITTED_MODEL")
                    continue
                eligible = inside_simplex(points,q) and all(
                    inside_simplex(sorted({x for k,o,x in source if o!=removed}),q)
                    for removed in local_owners)
                if not eligible:
                    self.assertIsNone(pair_result["scenarios"])
                    self.assertIsNone(pair_result["minimal_failing_pairs"])
                    continue
                self.assertEqual([c["removed_owners"] for c in pair_result["scenarios"]],
                                 list(map(list,combinations(local_owners,2))))
                failures = []
                for case in pair_result["scenarios"]:
                    omitted = case["removed_owners"]
                    remaining = {k:(o,x) for k,o,x in source if o not in omitted}
                    points = sorted({x for o,x in remaining.values()})
                    if inside_simplex(points,q):
                        self.assertEqual(case["status"],"INSIDE_SURVIVING_PROJECTED_HULL")
                        replay = [(*remaining[t["device_id"]], Fraction(t["weight"]))
                                  for t in case["donor_certificate"]]
                        self.assertEqual(sum(w for o,x,w in replay),1)
                        self.assertTrue(all(w>0 for o,x,w in replay))
                        self.assertEqual(tuple(sum(x[a]*w for o,x,w in replay)
                                               for a in range(2)),q)
                    else:
                        failures.append(omitted)
                        if not points:
                            self.assertEqual(case["status"],"NO_SURVIVING_OBSERVED_DONORS")
                            continue
                        self.assertEqual(case["status"],"OUTSIDE_SURVIVING_PROJECTED_HULL")
                        a,b = map(Fraction,case["witness"]["normal"])
                        c = max(a*x+b*y for x,y in points)
                        self.assertEqual(Fraction(case["witness"]["training_max"]),c)
                        self.assertEqual(Fraction(case["witness"]["strict_gap"]),a*q[0]+b*q[1]-c)
                        self.assertGreater(a*q[0]+b*q[1]-c,0)
                self.assertEqual(pair_result["minimal_failing_pairs"],failures)
                if q == (0,0):
                    self.assertEqual(failures,[["P","R"]])
        with self.assertRaisesRegex(ValueError,"pinned physical owner"):
            self.run_audit(docs,audit_owner_pair_deletion=True)
        # Singleton work coefficient is 6*5*(1+3+50)+3*2*(1+2+50)=1938;
        # pair work can't be budgeted independently.
        with patch("tools.audit_portable_ridge_joint_support.MAX_EDGE_CHECKS",2000):
            self.run_audit(docs,owner_map=owner_map,audit_owner_deletion=True)
            with self.assertRaisesRegex(ValueError,"owner-deletion work limit"):
                self.run_audit(docs,owner_map=owner_map,audit_owner_pair_deletion=True)

    def test_all_no_fitted_is_hold(self):
        _, report, train, queries = data()
        report["min_devices"] = 3
        for row in report["models"]:
            row.update(intercept=None, coefficients=None)
        result = self.run_audit((export(report), report, train, queries))
        self.assertTrue(all(row["status"] == "HOLD_NO_FITTED_MODEL" for row in result["queries"]))

    def test_simplex_oracle_exhaustive_small_sets(self):
        universe = tuple(product(range(3), repeat=2))
        for n in range(1, 5):
            for points in combinations(universe, n):
                hull = convex_hull([*points, points[0]])
                for q in product(range(-1, 4), repeat=2):
                    w = separator(hull, q)
                    self.assertEqual(w is None, inside_simplex(points, q), (points, q))
                    if w is None:
                        certificate = convex_certificate(hull, q)
                        self.assertTrue(1 <= len(certificate) <= 3)
                        weights = [Fraction(row["weight"]) for row in certificate]
                        self.assertTrue(all(x > 0 for x in weights))
                        self.assertEqual(sum(weights), 1)
                        self.assertEqual(tuple(sum(x * hull[row["vertex_index"]][axis]
                                                   for x, row in zip(weights, certificate, strict=True))
                                               for axis in range(2)), q)
                    else:
                        (a, b), c = w
                        self.assertEqual(c, max(a*x + b*y for x, y in points))
                        self.assertGreater(a*q[0] + b*q[1], c)

    def test_fractional_interior_and_boundary_certificates(self):
        hull = convex_hull([(0, 0), (2, 0), (2, 2), (0, 2)])
        self.assertEqual(convex_certificate(hull, (Fraction(1, 2), Fraction(1, 4))), [
            {"vertex_index": 0, "weight": "3/4"},
            {"vertex_index": 1, "weight": "1/8"},
            {"vertex_index": 2, "weight": "1/8"},
        ])
        self.assertEqual(convex_certificate(hull, (1, 1)), [
            {"vertex_index": 0, "weight": "1/2"},
            {"vertex_index": 2, "weight": "1/2"},
        ])

    def test_optional_certificates_have_same_model_mask_and_work_limit(self):
        artifact, report, train, queries = data()
        queries["rows"] = [{"device_id": "half", "x": ["1/2", "1/2"]}]
        docs = artifact, report, train, queries
        default = self.run_audit(docs)
        certified = self.run_audit(docs, certify_inside=True)
        checks = certified["queries"][0]["coordinates"]
        self.assertEqual(checks[0].pop("convex_certificate"), [
            {"vertex_index": 0, "weight": "3/4"},
            {"vertex_index": 1, "weight": "1/4"},
        ])
        self.assertEqual(certified, default)
        with patch("tools.audit_portable_ridge_joint_support.MAX_EDGE_CHECKS", 5):
            self.assertEqual(self.run_audit(docs), default)
            with self.assertRaisesRegex(ValueError, "work limit"):
                self.run_audit(docs, certify_inside=True)

    def test_reuses_frozen_roster_and_pin_checks(self):
        artifact, report, train, queries = data()
        for pair in (("temperature", "Temperature"), ("power", "power"), ("power",)):
            with self.assertRaisesRegex(ValueError, "feature names"):
                self.run_audit((artifact, report, train, queries), pair)
        with self.assertRaisesRegex(ValueError, "bytes"):
            audit(artifact, report, train, queries, pair=("power", "temperature"), train_sha256="0" * 64)
        changed = copy.deepcopy(report)
        changed["models"][0]["observed_devices"] = 3
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_audit((artifact, changed, train, queries))

    def test_nominal_membership_does_not_imply_box_membership(self):
        a, r, t, q = data()
        q["rows"] = [{"device_id": "x", "x": [1,1]}]
        box = {"features":["power", "temperature"],
               "rows":[{"device_id":"x", "bounds":[[0,2],[0,2]]}]}
        original = self.run_audit((a,r,t,q))
        augmented = self.run_audit((a,r,t,q), query_boxes=box)
        self.assertNotIn("query_box_bounds", original["queries"][0])
        row = augmented["queries"][0]
        self.assertEqual(row["query_box_bounds"], [["0","2"],["0","2"]])
        self.assertEqual(row["coordinates"][0]["status"], "INSIDE_PROJECTED_HULL")
        self.assertEqual(row["coordinates"][0]["query_box_status"], "BOX_PARTLY_INSIDE_PROJECTED_HULL")
        self.assertEqual(row["coordinates"][1]["query_box_status"], "BOX_PARTLY_INSIDE_PROJECTED_HULL")
        self.assertEqual(row["coordinates"][2], original["queries"][0]["coordinates"][2])
        for mutation in (
            {**box, "features":box["features"][::-1]},
            {**box, "rows":[]},
            {**box, "rows":[{"device_id":"y","bounds":[[0,2],[0,2]]}]},
            {**box, "rows":[{"device_id":"x","bounds":[[2,3],[0,2]]}]},
        ):
            with self.assertRaises(ValueError):
                self.run_audit((a,r,t,q), query_boxes=mutation)

    def test_simultaneous_box_support_is_not_per_coordinate_intersection(self):
        plan = {"features":[{"name":n,"scale":1} for n in ("power","temperature")],
                "grid":[{"branch":"up","voltage":i} for i in range(3)],
                "alpha":1,"min_devices":2}
        train = {"rows": [
            {"device_id":"a","x":[0,0],"y":[1,None,0]},
            {"device_id":"b","x":[2,0],"y":[2,None,None]},
            {"device_id":"c","x":[0,2],"y":[None,1,None]},
            {"device_id":"d","x":[2,2],"y":[None,2,None]},
        ]}
        queries = {"features":["power","temperature"],"rows":[{"device_id":"z","x":[1,1]}]}
        prediction_query = {"rows":queries["rows"]}
        report = {**predict(plan,train,prediction_query), "plan_sha256":pin(plan),
                  "train_sha256":pin(train),"queries_sha256":pin(prediction_query)}
        box = {"features":queries["features"], "rows":[{"device_id":"z","bounds":[[0,2],[0,2]]}]}
        docs = export(report), report, train, queries
        out = self.run_audit(docs, query_boxes=box, simultaneous_box_support=True)
        row = out["queries"][0]
        self.assertEqual([x.get("query_box_status") for x in row["coordinates"]],
                         ["BOX_PARTLY_INSIDE_PROJECTED_HULL"]*2+[None])
        self.assertEqual(row["simultaneous_projected_box_support"],
                         {"status":"NO_COMMON_POINT_IN_PROJECTED_HULLS"})
        self.assertNotIn("simultaneous_projected_box_support",
                         self.run_audit(docs, query_boxes=box)["queries"][0])
        with self.assertRaisesRegex(ValueError, "requires.*boxes"):
            self.run_audit(docs, simultaneous_box_support=True)
        with patch("tools.audit_portable_ridge_joint_support.MAX_EDGE_CHECKS", 100):
            self.run_audit(docs, query_boxes=box)
            with self.assertRaisesRegex(ValueError, "work limit"):
                self.run_audit(docs, query_boxes=box, simultaneous_box_support=True)

    def test_shared_witness_at_closed_boundary_and_no_model(self):
        a,r,t,q = data()
        q["rows"] = [{"device_id":"z","x":[1,1]}]
        box = {"features":q["features"], "rows":[{"device_id":"z","bounds":[[0,2],[0,2]]}]}
        res = self.run_audit((a,r,t,q), query_boxes=box, simultaneous_box_support=True)
        self.assertEqual(res["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"SOME_COMMON_POINT_IN_FITTED_PROJECTED_HULLS",
                          "projected_witness":["2","2"]})
        q["rows"][0]["x"]=[2,2]
        box["rows"][0]["bounds"]=[[2,2],[2,2]]
        res = self.run_audit((a,r,t,q), query_boxes=box, simultaneous_box_support=True)
        self.assertEqual(res["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"ENTIRE_BOX_IN_ALL_FITTED_PROJECTED_HULLS",
                          "projected_witness":["2","2"]})
        r["min_devices"] = 3
        for row in r["models"]:
            row.update(intercept=None, coefficients=None)
        res = self.run_audit((export(r),r,t,q), query_boxes=box, simultaneous_box_support=True)
        self.assertEqual(res["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"HOLD_NO_FITTED_MODEL"})

    def test_shared_witness_certificates_reconstruct_fractional_non_nominal_point(self):
        plan = {"features": [{"name": n, "scale": 1} for n in ("power", "temperature")],
                "grid": [{"branch": "up", "voltage": i} for i in range(3)],
                "alpha": 1, "min_devices": 2}
        train = {"rows": [
            {"device_id": "a", "x": [0, 0], "y": [1, None, 0]},
            {"device_id": "b", "x": [2, 2], "y": [2, None, None]},
            {"device_id": "c", "x": [0, 1], "y": [None, 1, None]},
            {"device_id": "d", "x": [3, 0], "y": [None, 2, None]},
        ]}
        q = {"features": ["power", "temperature"], "rows": [{"device_id": "z", "x": [2, 1]}]}
        pred_q = {"rows": q["rows"]}
        report = {**predict(plan, train, pred_q), "plan_sha256": pin(plan),
                  "train_sha256": pin(train), "queries_sha256": pin(pred_q)}
        artifact = export(report)
        docs = artifact, report, train, q
        box = {"features": q["features"], "rows": [{"device_id": "z", "bounds": [[0, 2], [0, 2]]}]}
        flags = {"query_boxes": box, "simultaneous_box_support": True}
        baseline = self.run_audit(docs, **flags)
        result = self.run_audit(docs, **flags, certify_inside=True)
        row = result["queries"][0]
        self.assertEqual([c["status"] for c in row["coordinates"]],
                         ["OUTSIDE_PROJECTED_HULL"] * 2 + ["NO_FITTED_MODEL"])
        self.assertTrue(all("convex_certificate" not in c for c in row["coordinates"]))
        joint = row["simultaneous_projected_box_support"]
        self.assertEqual(joint["projected_witness"], ["3/4", "3/4"])
        certs = joint.pop("projected_witness_certificates")
        self.assertEqual(result, baseline)
        self.assertEqual([c["coordinate_index"] for c in certs], [0, 1])
        self.assertEqual([[r["weight"] for r in c["convex_certificate"]] for c in certs],
                         [["5/8", "3/8"], ["3/4", "1/4"]])
        for cert in certs:
            vertices = result["coordinates"][cert["coordinate_index"]]["vertices"]
            weighted = [(Fraction(r["weight"]), vertices[r["vertex_index"]])
                        for r in cert["convex_certificate"]]
            self.assertTrue(all(w > 0 for w, _ in weighted))
            self.assertEqual(sum(w for w, _ in weighted), 1)
            self.assertEqual([sum(w * Fraction(v[d]) for w, v in weighted) for d in (0, 1)],
                             list(map(Fraction, joint["projected_witness"])))
        for roster, expected in (([artifact["grid"][1]], [1]), (artifact["grid"], [])):
            outcome = self.run_audit(docs, **flags, certify_inside=True,
                                     required_coordinates={"coordinates": roster})
            child = outcome["queries"][0]["simultaneous_projected_box_support"]
            self.assertEqual([c["coordinate_index"] for c in child.get("projected_witness_certificates", [])],
                             expected)
        # 155 nominal-plus-clipping checks fit; two common certificate checks do not.
        with patch("tools.audit_portable_ridge_joint_support.MAX_EDGE_CHECKS", 155):
            self.run_audit(docs, **flags)
            with self.assertRaisesRegex(ValueError, "work limit"):
                self.run_audit(docs, **flags, certify_inside=True)
        bad = {"status": "SOME_COMMON_POINT_IN_FITTED_PROJECTED_HULLS", "projected_witness": ["-1", "0"]}
        with patch("tools.audit_portable_ridge_joint_support.simultaneous_box_status", return_value=bad):
            with self.assertRaisesRegex(ValueError, "outside the frozen query box"):
                self.run_audit(docs, **flags, certify_inside=True)

    def test_replay_common_evidence_verifies_an_alternative_point_without_search(self):
        artifact, report, train, queries = data()
        names = ["power", "temperature"]
        queries["rows"] = [{"device_id": "probe", "x": [2, 2]}]
        boxes = {"features": names, "rows": [{"device_id": "probe", "bounds": [[0, 2], [0, 2]]}]}
        docs = artifact, report, train, queries
        generated = self.run_audit(docs, query_boxes=boxes,
                                   certify_inside=True, simultaneous_box_support=True)
        joint = generated["queries"][0]["simultaneous_projected_box_support"]
        proof = {k: copy.deepcopy(v) for k, v in joint.items() if k != "status"}
        proof["device_id"] = "probe"

        def verify(evidence, roster=None):
            return replay_common_evidence(*docs, pair=names, train_sha256=pin(train),
                                          evidence=evidence, query_boxes=boxes,
                                          required_coordinates=roster)

        with patch("tools.audit_portable_ridge_joint_support.simultaneous_box_status",
                   side_effect=AssertionError("replay must not search")), patch(
                   "tools.audit_portable_ridge_joint_support.convex_certificate",
                   side_effect=AssertionError("replay must not issue certificates")):
            self.assertEqual(verify(proof)["coordinate_indices"], [0, 1])
            subset = {"coordinates": artifact["grid"][:1]}
            alt = {"device_id": "probe", "projected_witness": ["3/4", "3/4"],
                   "projected_witness_certificates": [
                       {"coordinate_index": 0, "convex_certificate": [
                           {"vertex_index": 0, "weight": "5/8"},
                           {"vertex_index": 1, "weight": "3/8"}]}]}
            self.assertNotEqual(proof["projected_witness"], alt["projected_witness"])
            self.assertEqual(verify(alt, subset)["projected_witness"], ["3/4", "3/4"])
            self.assertEqual(verify(alt, subset)["coordinate_indices"], [0])

        alt = proof
        variants = []
        for field, value in (("device_id", "missing"), ("projected_witness", ["3", "3"]),
                             ("projected_witness", ["6/8", "3/4"]), ("status", "ENTIRE_BOX"),
                             ("projected_witness_certificates", alt["projected_witness_certificates"][:1])):
            variants.append({**alt, field: value})
        for field, value in (("vertex_index", -1), ("vertex_index", True), ("vertex_index", 0),
                             ("weight", "-1/4"), ("weight", "0"), ("weight", "1/2")):
            bad = copy.deepcopy(alt)
            bad["projected_witness_certificates"][0]["convex_certificate"][0][field] = value
            variants.append(bad)
        bad = copy.deepcopy(alt)
        bad["projected_witness_certificates"][1]["coordinate_index"] = 0
        variants.append(bad)
        for evidence in variants:
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                verify(evidence)
        one = {**alt, "projected_witness_certificates": alt["projected_witness_certificates"][:1]}
        self.assertEqual(verify(one, {"coordinates": artifact["grid"][:1]})["coordinate_indices"], [0])
        with self.assertRaisesRegex(ValueError, "fitted"):
            verify(proof, {"coordinates": [artifact["grid"][2]]})

    def test_three_pairwise_nonempty_hulls_need_not_have_common_point(self):
        hulls = [convex_hull(k) for k in (
            [(0,0),(0,2)],[(0,0),(2,0)],[(0,2),(2,0)])]
        spans = ((0,2),(0,2))
        def result(selected):
            return simultaneous_box_status(spans,[s for h in selected for s in halfspaces(h)],
                    [{"status":"INSIDE_PROJECTED_HULL",
                      "query_box_status":"BOX_PARTLY_INSIDE_PROJECTED_HULL"} for _ in selected])
        self.assertTrue(all("projected_witness" in result(h) for h in combinations(hulls,2)))
        self.assertEqual(result(hulls),{"status":"NO_COMMON_POINT_IN_PROJECTED_HULLS"})

    def test_required_grid_blocks_fitted_only_witness_on_unfitted_score_cell(self):
        a, r, t, q = data()
        q["rows"] = [{"device_id":"z","x":[2,2]}]
        box = {"features":q["features"], "rows":[{"device_id":"z","bounds":[[2,2],[2,2]]}]}
        flags = {"query_boxes":box, "simultaneous_box_support":True}
        legacy = self.run_audit((a,r,t,q), **flags)
        self.assertIn("projected_witness", legacy["queries"][0]["simultaneous_projected_box_support"])
        required = {"coordinates":[a["grid"][2], a["grid"][0]]}
        out = self.run_audit((a,r,t,q), **flags, required_coordinates=required)
        self.assertEqual(out["required_coordinate_indices"], [0,2])
        self.assertEqual(out["missing_required_fitted_coordinate_indices"], [2])
        self.assertEqual(out["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"HOLD_REQUIRED_COORDINATE_WITHOUT_FITTED_MODEL"})
        self.assertEqual(out["queries"][0]["coordinates"], legacy["queries"][0]["coordinates"])

    def test_required_subset_can_change_shared_region_without_certifying_omitted_cells(self):
        a, r, t, q = data()
        q["rows"] = [{"device_id":"z","x":[1,1]}]
        box = {"features":q["features"], "rows":[{"device_id":"z","bounds":[[1,1],[1,1]]}]}
        flags = {"query_boxes":box, "simultaneous_box_support":True}
        out = self.run_audit((a,r,t,q), **flags, required_coordinates={"coordinates":[a["grid"][0]]})
        self.assertEqual(out["required_coordinate_indices"], [0])
        self.assertEqual(out["missing_required_fitted_coordinate_indices"], [])
        self.assertEqual(out["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"ENTIRE_BOX_IN_ALL_REQUIRED_PROJECTED_HULLS",
                          "projected_witness":["1","1"]})
        self.assertEqual(out["queries"][0]["coordinates"][1]["status"], "OUTSIDE_PROJECTED_HULL")
        self.assertEqual(self.run_audit((a,r,t,q), **flags)["queries"][0]["simultaneous_projected_box_support"],
                         {"status":"NO_COMMON_POINT_IN_PROJECTED_HULLS"})
        for rows in ([], [a["grid"][0]]*2, [{"branch":"up","voltage":0}],
                     [{"branch":"up","voltage":"0/1"}], [{"branch":"down","voltage":"0"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.run_audit((a,r,t,q), **flags, required_coordinates={"coordinates":rows})

    def test_polygon_and_degenerate_box_geometry(self):
        def classify(points, rect):
            return query_box_status(convex_hull(points), rect,
                                    [(min(axis),max(axis)) for axis in zip(*points)])
        tri = ((0,0),(4,0),(0,4))
        self.assertEqual(classify(tri, ((0,2),(0,2))), "ENTIRE_BOX_INSIDE_PROJECTED_HULL")
        self.assertEqual(classify(tri, ((3,4),(3,4))), "BOX_DISJOINT_FROM_PROJECTED_HULL")
        self.assertEqual(classify(tri, ((2,3),(2,3))), "BOX_PARTLY_INSIDE_PROJECTED_HULL")
        seg = ((0,0),(4,4))
        self.assertEqual(classify(seg, ((1,1),(1,1))), "ENTIRE_BOX_INSIDE_PROJECTED_HULL")
        self.assertEqual(classify(seg, ((0,1),(2,3))), "BOX_DISJOINT_FROM_PROJECTED_HULL")
        # Segment intersects despite none of the box corners being on it.
        self.assertEqual(classify(seg, ((0,3),(1,2))), "BOX_PARTLY_INSIDE_PROJECTED_HULL")
        self.assertEqual(classify(((0,0),), ((-1,1),(-1,1))), "BOX_PARTLY_INSIDE_PROJECTED_HULL")
        self.assertEqual(classify(((0,0),), ((1,2),(-1,1))), "BOX_DISJOINT_FROM_PROJECTED_HULL")

    def test_publication_gate_checks_all_frozen_queries_and_required_cells(self):
        repo = Path(__file__).resolve().parents[1]
        artifact, report, train, queries = data()
        queries["rows"] = [{"device_id": "a", "x": [2, 2]},
                           {"device_id": "b", "x": [3, 3]}]
        boxes = {"features": queries["features"], "rows": [
            {"device_id": "a", "bounds": [[2, 2], [2, 2]]},
            {"device_id": "b", "bounds": [[3, 3], [3, 3]]}]}
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, obj):
                path = Path(tmp) / name
                path.write_bytes(encode(obj))
                return str(path), "--expected-" + name + "-sha256", pin(obj)

            docs = {name: write(name, obj) for name, obj in
                    zip(("artifact", "report", "train", "queries"),
                        (artifact, report, train, queries), strict=True)}
            cmd = [sys.executable, str(repo / "tools/audit_portable_ridge_joint_support.py"),
                   *(parts[0] for parts in docs.values()),
                   *(flag for parts in docs.values() for flag in parts[1:]),
                   "--features", *queries["features"], "--simultaneous-box-support"]

            def run(cells, both=False, gated=True):
                if both:
                    boxes["rows"][1]["bounds"] = [[2, 3], [2, 3]]
                return subprocess.run(cmd + ["--query-boxes", *write("query-boxes", boxes),
                                      "--required-coordinates",
                                      *write("required-coordinates", {"coordinates": cells})]
                                      + (["--require-common-support"] if gated else []),
                                      capture_output=True, text=True)

            bad = run(artifact["grid"][:2])
            self.assertEqual(bad.returncode, 1, bad.stderr)
            gate = json.loads(bad.stdout)["required_common_support_gate"]
            self.assertEqual((gate["status"], gate["blocked_device_ids"], gate["checked_query_count"]),
                             ("HOLD", ["b"], 2))
            legacy = run(artifact["grid"][:2], gated=False)
            self.assertEqual(legacy.returncode, 0)
            self.assertNotIn("required_common_support_gate", json.loads(legacy.stdout))
            good = run(artifact["grid"][:2], both=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["required_common_support_gate"]
                             ["blocked_device_ids"], [])
            unfitted = run(artifact["grid"])
            self.assertEqual(unfitted.returncode, 1, unfitted.stderr)
            self.assertEqual(json.loads(unfitted.stdout)["required_common_support_gate"]
                             ["blocked_device_ids"], ["a", "b"])
            invalid = subprocess.run(cmd + ["--require-common-support"],
                                     capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(invalid.stdout)
            self.assertIn("required coordinate roster", invalid.stderr)

    def test_cli_enforces_exact_pins(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            paths, flags = [], []
            for name, obj in zip(("artifact", "report", "train", "queries"), data(), strict=True):
                p = Path(tmp) / name
                p.write_bytes(encode(obj))
                paths.append(str(p))
                flags.extend(["--expected-" + name + "-sha256", pin(obj)])
            cmd = [sys.executable, str(repo / "tools/audit_portable_ridge_joint_support.py"),
                   *paths, *flags, "--features", "power", "temperature"]
            first = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(first.stdout)["queries_sha256"], flags[-1])
            owner_doc = {"device_to_physical_owner":
                         dict(zip("ABCDZJR", ("P","P","C","D","Z","J","R"),strict=True))}
            owner_path = Path(tmp) / "owners"
            owner_path.write_bytes(encode(owner_doc))
            owner_args = ["--audit-owner-deletion","--physical-owner-map",str(owner_path),
                          "--expected-physical-owner-map-sha256",pin(owner_doc)]
            pinned_owner_result = subprocess.run(cmd + owner_args,check=True,
                                                capture_output=True,text=True)
            payload = json.loads(pinned_owner_result.stdout)
            self.assertEqual(payload["physical_owner_map_sha256"],pin(owner_doc))
            self.assertIn("nominal_projected_owner_deletion",payload["queries"][0])
            pair_args = ["--audit-owner-pair-deletion", *owner_args[1:]]
            paired = subprocess.run(cmd + pair_args,check=True,capture_output=True,text=True)
            self.assertIn("nominal_projected_owner_pair_deletion",json.loads(paired.stdout)["queries"][0])
            bad_owner = subprocess.run(cmd + owner_args[:-1] + ["0"*64],
                                       capture_output=True,text=True)
            self.assertEqual(bad_owner.returncode,2)
            self.assertIn("SHA-256 mismatch",bad_owner.stderr)
            self.assertFalse(bad_owner.stdout)
            certified = subprocess.run(cmd + ["--certify-inside"], check=True,
                                       capture_output=True, text=True)
            self.assertEqual(json.loads(certified.stdout)["queries_sha256"], flags[-1])
            nominal_rows = data()[3]["rows"]
            boxes = {"features":["power","temperature"], "rows":[
                {"device_id":r["device_id"],"bounds":[[x,x] for x in r["x"]]} for r in nominal_rows]}
            box_path = Path(tmp) / "boxes"
            box_path.write_bytes(encode(boxes))
            box_args = ["--query-boxes", str(box_path), "--expected-query-boxes-sha256", pin(boxes)]
            checked = subprocess.run(cmd + box_args, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(checked.stdout)["query_boxes_sha256"], pin(boxes))
            simultaneous = subprocess.run(cmd + box_args + ["--simultaneous-box-support", "--certify-inside"],
                                          check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(simultaneous.stdout)["queries"][0]
                             ["simultaneous_projected_box_support"]["projected_witness"], ["2","2"])
            self.assertEqual(len(json.loads(simultaneous.stdout)["queries"][0]
                                 ["simultaneous_projected_box_support"]["projected_witness_certificates"]), 2)
            joint = json.loads(simultaneous.stdout)["queries"][0]["simultaneous_projected_box_support"]
            evidence = {k: v for k, v in joint.items() if k != "status"}
            evidence["device_id"] = json.loads(simultaneous.stdout)["queries"][0]["device_id"]
            evidence_file = Path(tmp) / "proof"
            evidence_file.write_bytes(encode(evidence))
            replay_flags = ["--common-evidence", str(evidence_file),
                            "--expected-common-evidence-sha256", pin(evidence)]
            replayed = subprocess.run(cmd + box_args + replay_flags, check=True,
                                      capture_output=True, text=True)
            self.assertEqual(json.loads(replayed.stdout)["status"], "COMMON_PROJECTED_POINT_VERIFIED")
            bad_proof = subprocess.run(cmd + box_args + replay_flags[:-1] + ["0"*64],
                                       capture_output=True, text=True)
            self.assertEqual(bad_proof.returncode, 2)
            self.assertIn("SHA-256 mismatch", bad_proof.stderr)
            self.assertFalse(bad_proof.stdout)
            req = {"coordinates":[data()[0]["grid"][2]]}
            req_path = Path(tmp) / "required"
            req_path.write_bytes(encode(req))
            req_args = ["--required-coordinates", str(req_path), "--expected-required-coordinates-sha256", pin(req)]
            strict = subprocess.run(cmd + box_args + ["--simultaneous-box-support"] + req_args,
                                    check=True, capture_output=True, text=True)
            payload = json.loads(strict.stdout)
            self.assertEqual(payload["required_coordinates_sha256"], pin(req))
            self.assertEqual(payload["missing_required_fitted_coordinate_indices"], [2])
            self.assertEqual(payload["queries"][0]["simultaneous_projected_box_support"],
                             {"status":"HOLD_REQUIRED_COORDINATE_WITHOUT_FITTED_MODEL"})
            for more in (box_args + req_args, box_args + ["--simultaneous-box-support"] + req_args[:-1] + ["0"*64]):
                bad = subprocess.run(cmd + more, capture_output=True, text=True)
                self.assertEqual(bad.returncode, 2)
                self.assertFalse(bad.stdout)
            no_boxes = subprocess.run(cmd + ["--simultaneous-box-support"],
                                      capture_output=True, text=True)
            self.assertEqual(no_boxes.returncode, 2)
            box_path.write_bytes(encode(boxes) + b" ")
            wrong_pin = subprocess.run(cmd + box_args, capture_output=True, text=True)
            self.assertEqual(wrong_pin.returncode, 2)
            self.assertIn("SHA-256 mismatch", wrong_pin.stderr)
            with Path(paths[-1]).open("ab") as f:
                f.write(b"\n")
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertEqual(second.stdout, "")
            self.assertIn("SHA-256 mismatch", second.stderr)


if __name__ == "__main__":
    unittest.main()
