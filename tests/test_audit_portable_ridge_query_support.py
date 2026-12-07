import copy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_portable_ridge_query_support import (
    _deletion_query_results, _joint_deletion_query_results, audit, owner_deletion_intersection,
    process_and_owner_deletion_intersection, process_deletion_intersection,
)
from tools.predict_curve_from_saved_ridge import export
from tools.predict_curve_masked_ridge import predict


def encode(doc):
    return json.dumps(doc, sort_keys=True).encode()


def pin(doc):
    return sha256(encode(doc)).hexdigest()


def data():
    plan = {
        "features": [{"name": "power", "scale": 3}, {"name": "temperature", "scale": 2}],
        "grid": [{"branch": "up", "voltage": i} for i in range(3)],
        "alpha": 1, "min_devices": 2,
    }
    train = {"rows": [
        {"device_id": "A", "x": [0, 0], "y": [0, None, 0]},
        {"device_id": "B", "x": [2, 2], "y": [1, 1, None]},
        {"device_id": "C", "x": [4, 4], "y": [None, 2, None]},
        {"device_id": "D", "x": [90, 90], "y": [None, None, None]},
    ]}
    base_queries = {"rows": [{"device_id": "baseline", "x": [0, 0]}]}
    report = {**predict(plan, train, base_queries), "plan_sha256": pin(plan),
              "train_sha256": pin(train), "queries_sha256": pin(base_queries)}
    queries = {"features": ["power", "temperature"], "rows": [
        {"device_id": "Z", "x": [0, 4]},
        {"device_id": "J", "x": [2, 2]},
        {"device_id": "R", "x": ["5/2", "3/2"]},
    ]}
    return export(report), report, train, queries


class PortableRidgeSupportTests(unittest.TestCase):
    def test_simultaneous_deletion_reveals_a_gap_missed_by_both_separate_audits(self):
        rows = [(owner, (value,)) for owner, value in zip("abc", (0,1,2))]
        groups = dict(zip("abc", "XYZ"))
        separate = process_deletion_intersection([(groups[o], x) for o,x in rows], ["x"])
        self.assertEqual(separate, owner_deletion_intersection(rows, ["x"]))
        self.assertEqual(separate["features"][0]["lower"], "1")
        self.assertEqual(separate["features"][0]["upper"], "1")
        combined = process_and_owner_deletion_intersection(rows, ["x"], groups)
        self.assertEqual(combined["eligible_deletion_pairs"], 6)
        self.assertEqual(combined["features"][0], {
            "feature":"x", "lower":"2", "upper":"0", "status":"EMPTY"})

    def test_joint_deletion_matches_literal_scenarios_with_aliases(self):
        from itertools import product
        owners = ("a","b","c","d")
        for labels in product("XYZ", repeat=4):
            mapping = dict(zip(owners, labels, strict=True))
            for values in product(range(3), repeat=4):
                rows = list(zip(owners, [(v, 3-v) for v in values], strict=True))
                rows += [("a", (2,5)), ("c", (1,1))]
                remaining = [
                    [v for who,v in rows if mapping[who] != group and who != owner]
                    for group in sorted(set(labels)) for owner in owners
                    if mapping[owner] != group]
                result = process_and_owner_deletion_intersection(rows, ["x","y"], mapping)
                self.assertEqual(result["eligible_deletion_pairs"], len(remaining))
                if not remaining or not all(remaining):
                    self.assertIsNone(result["features"])
                    self.assertEqual(result["status"], ("HOLD_A_JOINT_DELETION_LEAVES_NO_LOCAL_DONORS"
                        if remaining else "HOLD_NO_ELIGIBLE_PROCESS_OWNER_PAIR"))
                    continue
                for k, f in enumerate(result["features"]):
                    lo = max(min(v[k] for v in scenario) for scenario in remaining)
                    hi = min(max(v[k] for v in scenario) for scenario in remaining)
                    self.assertEqual((f["lower"], f["upper"]), (str(lo),str(hi)))

    def test_joint_query_witness_and_single_scope_flags_match_literal_removals(self):
        from itertools import product
        owners = ("a", "b", "c", "d")
        for labels, values in product(("XXYZ", "XXYY", "XYZW"), product(range(3), repeat=4)):
            groups = dict(zip(owners, labels, strict=True))
            rows = list(zip(owners, [(v,) for v in values], strict=True))
            rows += [("a", (2,)), ("c", (1,))]
            c = process_and_owner_deletion_intersection(rows, ["x"], groups, evidence=True)
            for query in range(-1, 4):
                result, = _joint_deletion_query_results(
                    [{"coordinate_index": 7, **c}], {"Q": (query,)})
                violations = {v["side"]: v for v in result["violations"]}
                for side, sign in (("below", 1), ("above", -1)):
                    x = sign * query

                    def surviving(group=None, owner=None):
                        return min(sign * v for who, (v,) in rows
                                   if who != owner and groups[who] != group)

                    endpoint = max(surviving(group, owner)
                                   for group in set(labels) for owner in owners
                                   if groups[owner] != group)
                    self.assertEqual(side in violations, x < endpoint)
                    if side not in violations:
                        continue
                    v = violations[side]
                    group, owner = v["removed_process_group"], v["removed_other_owner"]
                    self.assertNotEqual(groups[owner], group)
                    self.assertEqual(surviving(group, owner), endpoint)
                    self.assertEqual(v["surviving_endpoint"], str(sign * endpoint))
                    self.assertEqual(v["gap"], str(endpoint - x))
                    self.assertEqual(v["coordinate_index"], 7)
                    before = x < surviving()
                    owner_only = any(x < surviving(owner=o) for o in owners)
                    process_only = any(x < surviving(group=g) for g in set(labels))
                    self.assertEqual((v["outside_before_deletion"],
                                      v["outside_after_some_single_owner_deletion"],
                                      v["outside_after_some_single_process_deletion"],
                                      v["joint_only_on_this_coordinate_feature_side"]),
                                     (before, owner_only, process_only,
                                      not (before or owner_only or process_only)))

    def test_joint_audit_only_observed_donors_and_no_default_change(self):
        docs = data()
        ids = {k:k for k in "ABCDJRZ"}
        lineage = {"device_to_physical_owner": ids, "physical_owner_to_process_group": ids}
        flags = dict(train_sha256=pin(docs[2]), owner_map=lineage)
        got = audit(*docs, **flags, audit_process_and_owner_deletion=True)
        ranges = got.pop("leave_one_process_and_other_owner_out_ranges")
        queries = got.pop("leave_one_process_and_other_owner_out_queries")
        self.assertTrue(all(q["status"] == "HOLD_INSUFFICIENT_JOINT_DELETION_DONORS"
                            and q["held_coordinate_indices"] == [0, 1] for q in queries))
        self.assertEqual(got, audit(*docs, **flags))
        # Masked-out owners for each coordinate cannot serve as backups.
        for index in (0,1):
            self.assertEqual(ranges[index]["eligible_deletion_pairs"], 2)
            self.assertEqual(ranges[index]["status"], "HOLD_A_JOINT_DELETION_LEAVES_NO_LOCAL_DONORS")
        self.assertEqual(ranges[2]["status"], "HOLD_NO_FITTED_MODEL")
        with self.assertRaisesRegex(ValueError, "owner-to-process"):
            audit(*docs, train_sha256=pin(docs[2]), audit_process_and_owner_deletion=True)

    def run_audit(self, docs):
        return audit(*docs, train_sha256=pin(docs[2]))

    def test_coordinate_local_masks_and_exact_gaps(self):
        out = self.run_audit(data())
        coordinates = out["coordinates"]
        self.assertEqual(out["fitted_coordinates"], 2)
        self.assertEqual([c["observed_devices"] for c in coordinates], [2, 2, 1])
        self.assertEqual(coordinates[0]["ranges"][0], {"feature": "power", "min": "0", "max": "2"})
        self.assertEqual(coordinates[1]["ranges"][0], {"feature": "power", "min": "2", "max": "4"})
        self.assertEqual(coordinates[2]["status"], "NO_FITTED_MODEL")
        self.assertIsNone(coordinates[2]["ranges"])
        self.assertEqual([q["device_id"] for q in out["queries"]], ["J", "R", "Z"])
        self.assertEqual(out["queries"][0]["status"], "INSIDE_MARGINAL_RANGES_FOR_FITTED_COORDINATES")
        self.assertEqual(out["queries"][1]["violations"], [
            {"coordinate_index": 0, "gaps": [{"feature": "power", "side": "above", "gap": "1/2"}]},
            {"coordinate_index": 1, "gaps": [{"feature": "temperature", "side": "below", "gap": "1/2"}]},
        ])

    def test_inside_marginal_box_but_not_joint_support(self):
        artifact, report, train, queries = data()
        # Restrict the demonstration to the first fitted coordinate.
        artifact["grid"] = artifact["grid"][:1]
        artifact["weights"] = artifact["weights"][:1]
        report["grid"] = report["grid"][:1]
        report["models"] = report["models"][:1]
        for row in train["rows"]:
            row["y"] = row["y"][:1]
        report["train_sha256"] = pin(train)
        queries["rows"] = [{"device_id": "anti-diagonal", "x": [0, 2]}]
        out = self.run_audit((artifact, report, train, queries))
        self.assertEqual(out["queries"][0]["status"], "INSIDE_MARGINAL_RANGES_FOR_FITTED_COORDINATES")
        self.assertIn("NOT_JOINT", out["scope"])

    def test_no_fitted_model_remains_hold(self):
        _, report, train, queries = data()
        report["min_devices"] = 3
        for row in report["models"]:
            row.update(intercept=None, coefficients=None)
        out = self.run_audit((export(report), report, train, queries))
        self.assertEqual(out["fitted_coordinates"], 0)
        self.assertEqual({q["status"] for q in out["queries"]}, {"HOLD_NO_FITTED_MODEL"})

    def test_refuse_bad_training_pin_artifact_counts_or_feature_order(self):
        artifact, report, train, queries = data()
        with self.assertRaisesRegex(ValueError, "bytes"):
            audit(artifact, report, train, queries, train_sha256="0" * 64)
        changed = copy.deepcopy(artifact)
        changed["weights"][0]["intercept"] = "1024"
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.run_audit((changed, report, train, queries))
        changed_report = copy.deepcopy(report)
        changed_report["models"][0]["observed_devices"] = 3
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_audit((artifact, changed_report, train, queries))
        queries["features"].reverse()
        with self.assertRaisesRegex(ValueError, "feature order"):
            self.run_audit((artifact, report, train, queries))

    def test_refuse_overlap_duplicate_or_invalid_query(self):
        for rows, error in (
            ([{"device_id": "A", "x": [0, 0]}], "overlap"),
            ([{"device_id": "J", "x": [0, 0]}] * 2, "duplicate"),
            ([{"device_id": "J", "x": [0, None]}], "exact query"),
        ):
            with self.subTest(error=error):
                artifact, report, train, queries = data()
                queries["rows"] = rows
                with self.assertRaisesRegex(ValueError, error):
                    self.run_audit((artifact, report, train, queries))

    def test_exact_owner_partition_rejects_alias_overlap_even_on_unobserved_training_row(self):
        docs = data()
        owners = dict(A="train-a", B="train-a", C="train-c", D="train-d",
                      J="test-j", R="test-j", Z="test-z")
        crosswalk = {"device_to_physical_owner": owners}
        self.assertNotIn("physical_owner_partition", self.run_audit(docs))
        result = audit(*docs, train_sha256=pin(docs[2]), owner_map=crosswalk)
        self.assertEqual(result["physical_owner_partition"], {
            "status": "DISJOINT_DECLARED_PHYSICAL_OWNERS", "training_owners": 3,
            "query_owners": 2})
        self.assertEqual(result.pop("physical_owner_coordinate_support"), [
            {"coordinate_index": i, "observed_rows": n,
             "declared_physical_owners": o,
             "fitted_row_minimum_met_by_declared_owner_count": o >= 2}
            for i, (n, o) in enumerate(((2, 1), (2, 2), (1, 1)))
        ])
        del result["physical_owner_partition"]
        self.assertEqual(result, self.run_audit(docs))
        for k in ("A", "D"):
            new = dict(owners, J=owners[k])
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "physical owner overlap"):
                audit(*docs, train_sha256=pin(docs[2]),
                      owner_map={"device_to_physical_owner": new})
        for new in (dict(owners, extra="x"), {k:v for k,v in owners.items() if k != "D"},
                    dict(owners, R=["test-j"]), dict(owners, R="test j")):
            with self.assertRaises(ValueError):
                audit(*docs, train_sha256=pin(docs[2]),
                      owner_map={"device_to_physical_owner": new})

    def test_owner_exclusion_does_not_imply_held_process_group(self):
        from itertools import product
        docs = data()
        owners = dict(A="a", B="a", C="c", D="d", J="j", R="j", Z="z")
        for labels in product(("X", "Y", "Z"), repeat=5):
            groups = dict(zip(("a", "c", "d", "j", "z"), labels, strict=True))
            crosswalk = {"device_to_physical_owner": owners,
                         "physical_owner_to_process_group": groups}
            fit, held = set(labels[:3]), set(labels[3:])
            if fit & held:
                with self.assertRaisesRegex(ValueError, "process group overlap"):
                    audit(*docs, train_sha256=pin(docs[2]), owner_map=crosswalk)
            else:
                got = audit(*docs, train_sha256=pin(docs[2]), owner_map=crosswalk)
                self.assertEqual(got["physical_owner_partition"]["process_group_partition"],
                    {"status": "DISJOINT_DECLARED_PROCESS_GROUPS",
                     "training_groups": len(fit), "query_groups": len(held)})

    def test_local_fit_mask_and_process_census_are_separate_from_partition(self):
        docs = data()
        owners = dict(A="a", B="b", C="c", D="d", J="j", R="j", Z="z")
        crosswalk = {
            "device_to_physical_owner": owners,
            "physical_owner_to_process_group": dict(a="X", b="X", c="Y", d="Z", j="Q", z="Q"),
        }
        result = audit(*docs, train_sha256=pin(docs[2]), owner_map=crosswalk)
        self.assertEqual(result["physical_owner_partition"]["process_group_partition"]["training_groups"], 3)
        support = result["physical_owner_coordinate_support"]
        self.assertEqual([c["declared_physical_owners"] for c in support], [2, 2, 1])
        self.assertEqual([c["declared_process_groups"] for c in support], [1, 2, 1])
        self.assertEqual(result["fitted_coordinates"], 2)
        self.assertEqual(result["coordinates"], self.run_audit(docs)["coordinates"])

    def test_no_donors_in_one_coordinate_reports_zero_not_missing_scope(self):
        _, report, train, queries = data()
        train["rows"][0]["y"][2] = None
        report["models"][2]["observed_devices"] = 0
        report["train_sha256"] = pin(train)
        owners = {k: k for k in "ABCDJRZ"}
        crosswalk = {"device_to_physical_owner": owners,
                     "physical_owner_to_process_group": owners}
        result = audit(export(report), report, train, queries, train_sha256=pin(train),
                       owner_map=crosswalk)
        self.assertEqual(result["physical_owner_coordinate_support"][-1], {
            "coordinate_index": 2, "observed_rows": 0, "declared_physical_owners": 0,
            "fitted_row_minimum_met_by_declared_owner_count": False, "declared_process_groups": 0,
        })

    def test_held_process_group_declaration_requires_all_owners_including_masked_rows(self):
        docs = data()
        owners = {k:k for k in "ABCDJRZ"}
        full = {k:k for k in owners}
        for groups in (None, dict(full, extra="other"), dict(full, D=[]),
                       {k:v for k,v in full.items() if k != "D"}, dict(full, J="D")):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                audit(*docs, train_sha256=pin(docs[2]), owner_map={
                    "device_to_physical_owner": owners,
                    "physical_owner_to_process_group": groups})

    def test_literal_deletions_with_tied_endpoints_and_aliased_extremal_rows(self):
        from itertools import product
        for labels in product(("a", "b", "c"), repeat=4):
            ids = sorted(set(labels))
            for values in product((0, 1, 2), repeat=4):
                paired = list(zip(labels, ((v, 2-v) for v in values), strict=True))
                result = owner_deletion_intersection(paired, ("x", "y"))
                if len(ids) == 1:
                    self.assertIsNone(result["features"])
                    continue
                survivors = [[x for owner, x in paired if owner != k] for k in ids]
                for i, rec in enumerate(result["features"]):
                    lo = max(min(x[i] for x in remainder) for remainder in survivors)
                    hi = min(max(x[i] for x in remainder) for remainder in survivors)
                    self.assertEqual((rec["lower"], rec["upper"], rec["status"]),
                                     (str(lo), str(hi), "NONEMPTY" if lo <= hi else "EMPTY"))

    def test_deletion_diagnostic_opt_in_preserves_masks_and_query_calls(self):
        docs = data()
        owners = dict(A="fit1", B="fit2", C="fit2", D="unused", J="query", R="query", Z="query")
        crosswalk = {"device_to_physical_owner": owners}
        options = {"train_sha256": pin(docs[2]), "owner_map": crosswalk}
        got = audit(*docs, **options, audit_owner_deletion=True)
        self.assertEqual(got.pop("leave_one_declared_owner_out_ranges"), [
            {"coordinate_index": 0, "status": "EMPTY_MARGINAL_INTERSECTION",
             "features": [{"feature": f, "lower": "2", "upper": "0", "status": "EMPTY"}
                          for f in ("power", "temperature")]},
            {"coordinate_index": 1, "status": "HOLD_FEWER_THAN_TWO_OWNERS", "features": None},
            {"coordinate_index": 2, "status": "HOLD_NO_FITTED_MODEL", "features": None},
        ])
        decisions = got.pop("leave_one_declared_owner_out_queries")
        self.assertEqual([q["device_id"] for q in decisions], ["J", "R", "Z"])
        for query in decisions:
            self.assertEqual(query["status"], "OUTSIDE_SINGLE_DELETION_MARGINAL_SUPPORT")
            self.assertEqual(query["held_fitted_coordinates"], [1])
            self.assertEqual(query["violations"], [{"coordinate_index": 0, "gaps": [
                {"feature": f, "side": "empty_intersection"} for f in ("power", "temperature")
            ]}])
        self.assertEqual(got, audit(*docs, **options))
        with self.assertRaisesRegex(ValueError, "requires.*owner map"):
            audit(*docs, train_sha256=pin(docs[2]), audit_owner_deletion=True)

    def test_process_deletion_groups_distinct_owners_without_using_masked_group(self):
        docs = data()
        owners = {k: k for k in "ABCDJRZ"}
        scope = {
            "device_to_physical_owner": owners,
            "physical_owner_to_process_group": dict(A="g", B="g", C="h", D="unused",
                                                    J="query", R="query", Z="query"),
        }
        opts = {"train_sha256": pin(docs[2]), "owner_map": scope, "audit_owner_deletion": True}
        result = audit(*docs, **opts, audit_process_deletion=True)
        diagnostic = result.pop("leave_one_declared_process_group_out_ranges")
        self.assertEqual(diagnostic, [
            {"coordinate_index": 0, "status": "HOLD_FEWER_THAN_TWO_PROCESS_GROUPS",
             "features": None},
            {"coordinate_index": 1, "status": "EMPTY_MARGINAL_INTERSECTION",
             "features": [{"feature": f, "lower": "4", "upper": "2", "status": "EMPTY"}
                          for f in ("power", "temperature")]},
            {"coordinate_index": 2, "status": "HOLD_NO_FITTED_MODEL", "features": None},
        ])
        self.assertEqual(result["leave_one_declared_owner_out_ranges"][0]["status"],
                         "EMPTY_MARGINAL_INTERSECTION")
        decisions = result.pop("leave_one_declared_process_group_out_queries")
        self.assertTrue(all(q["status"] == "OUTSIDE_SINGLE_DELETION_MARGINAL_SUPPORT"
                            and q["held_fitted_coordinates"] == [0]
                            and q["violations"][0]["coordinate_index"] == 1 for q in decisions))
        self.assertEqual(result, audit(*docs, **opts))
        for invalid in (None, {"device_to_physical_owner": owners},
                        {**scope, "physical_owner_to_process_group": {"A": "g"}}):
            with self.assertRaises(ValueError):
                audit(*docs, train_sha256=pin(docs[2]), owner_map=invalid,
                      audit_process_deletion=True)

    def test_deletion_witnesses_match_literal_lex_first_removal_on_each_side(self):
        from itertools import product
        candidates = {str(v): (v,) for v in range(-1, 4)}
        for labels in product(("b", "a", "c"), repeat=4):
            names = sorted(set(labels))
            if len(names) < 2:
                continue
            for positions in product(range(3), repeat=4):
                given = list(zip(labels, [(v,) for v in positions], strict=True))
                coord = owner_deletion_intersection(given, ["x"], witnesses=True)
                output = _deletion_query_results([{"coordinate_index": 0, **coord}],
                                                 candidates, witnesses=True)
                for q in output:
                    v = int(q["device_id"])
                    low, high = [], []
                    for label in names:
                        rest = [x for other, (x,) in given if label != other]
                        if v < min(rest):
                            low.append({"removed_label": label, "side": "below",
                                        "surviving_endpoint": str(min(rest))})
                        if v > max(rest):
                            high.append({"removed_label": label, "side": "above",
                                         "surviving_endpoint": str(max(rest))})
                    expected = low[:1] + high[:1]
                    result = (q["violations"][0]["gaps"][0]["failure_witnesses"]
                              if q["violations"] else [])
                    self.assertEqual(result, expected)

    def test_deletion_witness_flag_is_opt_in_and_exhibits_no_surviving_donors(self):
        docs = data()
        keys = {row["device_id"] for row in docs[2]["rows"] + docs[3]["rows"]}
        scope = {"device_to_physical_owner": {k: "only" if k in {"A", "B", "C"} else k
                                            for k in keys}}
        options = {"train_sha256": pin(docs[2]), "owner_map": scope}
        with self.assertRaisesRegex(ValueError, "requires? an enabled"):
            audit(*docs, **options, audit_deletion_witnesses=True)
        plain = audit(*docs, **options, audit_owner_deletion=True)
        witnessed = audit(*docs, **options, audit_owner_deletion=True,
                          audit_deletion_witnesses=True)
        for item in witnessed["leave_one_declared_owner_out_queries"]:
            held = item.pop("held_coordinate_witnesses")
            self.assertEqual([h["coordinate_index"] for h in held], [0, 1])
            self.assertTrue(all(h["removed_label"] == "only" and
                                h["reason"] == "REMOVAL_LEAVES_NO_LOCAL_DONORS" for h in held))
        self.assertEqual(witnessed, plain)

    def test_query_membership_matches_literal_group_deletions(self):
        from itertools import product
        names = ("power", "temperature")
        candidates = {str(i): (i, i+1) for i in range(-1, 4)}
        for labels in product("abc", repeat=3):
            donors = sorted(set(labels))
            for values in product(range(3), repeat=3):
                points = list(zip(labels, ((v, v+1) for v in values), strict=True))
                bounds = owner_deletion_intersection(points, names)
                decisions = _deletion_query_results([{**bounds, "coordinate_index": 0}], candidates)
                for result in decisions:
                    x = candidates[result["device_id"]]
                    if len(donors) < 2:
                        expected = "HOLD_INSUFFICIENT_DELETION_DONORS"
                    else:
                        remaining = [[p for g,p in points if g != deleted] for deleted in donors]
                        inside = all(min(p[j] for p in keep) <= v <= max(p[j] for p in keep)
                                     for keep in remaining for j, v in enumerate(x))
                        expected = ("INSIDE_ALL_SINGLE_DELETION_MARGINAL_RANGES" if inside
                                    else "OUTSIDE_SINGLE_DELETION_MARGINAL_SUPPORT")
                    self.assertEqual(result["status"], expected)

    def test_diagnostic_exact_nonempty_gaps_hold_and_unfitted_are_distinct(self):
        from fractions import Fraction
        query = {"Q": (Fraction(3,2),)}
        known = {"coordinate_index": 0, "status": "NONEMPTY_MARGINAL_INTERSECTION",
                 "features": [{"feature": "f", "lower": "1/6", "upper": "3/2"}]}
        held = {"coordinate_index": 1, "status": "HOLD_FEWER_THAN_TWO_PROCESS_GROUPS",
                "features": None}
        nofit = {"coordinate_index": 2, "status": "HOLD_NO_FITTED_MODEL", "features": None}
        self.assertEqual(_deletion_query_results([nofit], query)[0]["status"], "HOLD_NO_FITTED_MODEL")
        self.assertEqual(_deletion_query_results([known, nofit], query)[0]["status"],
                         "INSIDE_ALL_SINGLE_DELETION_MARGINAL_RANGES")
        self.assertEqual(_deletion_query_results([known, held, nofit], query)[0]["status"],
                         "HOLD_INSUFFICIENT_DELETION_DONORS")
        known["features"][0]["upper"] = "4/3"
        result = _deletion_query_results([known, held, nofit], query)[0]
        self.assertEqual(result, {"device_id": "Q", "status": "OUTSIDE_SINGLE_DELETION_MARGINAL_SUPPORT",
                                 "held_fitted_coordinates": [1], "violations": [
            {"coordinate_index": 0, "gaps": [{"feature": "f", "side": "above", "gap": "1/6"}]}
        ]})

    def test_cli_pins_owner_crosswalk_and_rejects_foreign_alias(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            paths, flags = [], []
            for name, obj in zip(("artifact", "report", "train", "queries"), data(), strict=True):
                path = Path(tmp) / name
                path.write_bytes(encode(obj))
                paths.append(str(path))
                flags.extend(["--expected-" + name + "-sha256", pin(obj)])
            path = Path(tmp) / "owners"
            crosswalk = {"device_to_physical_owner": {k:k for k in "ABCDJRZ"}}
            path.write_bytes(encode(crosswalk))
            cmd = [sys.executable, str(repo / "tools/audit_portable_ridge_query_support.py"),
                   *paths, *flags, "--physical-owner-map", str(path),
                   "--expected-physical-owner-map-sha256"]
            first = json.loads(subprocess.run(cmd+[pin(crosswalk)], check=True,
                                              capture_output=True, text=True).stdout)
            self.assertEqual(first["physical_owner_map_sha256"], pin(crosswalk))
            crosswalk["device_to_physical_owner"]["J"] = "A"
            old = first["physical_owner_map_sha256"]
            path.write_bytes(encode(crosswalk))
            for digest, error in ((old,"SHA-256 mismatch"),
                                   (pin(crosswalk),"physical owner overlap")):
                r = subprocess.run(cmd+[digest], capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, "")
                self.assertIn(error, r.stderr)

    def test_cli_reads_pinned_bytes_rejects_mutation(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            paths, flags = [], []
            for name, obj in zip(("artifact", "report", "train", "queries"), data(), strict=True):
                path = Path(tmp) / name
                path.write_bytes(encode(obj))
                paths.append(str(path))
                flags.extend(["--expected-" + name + "-sha256", pin(obj)])
            cmd = [sys.executable, str(repo / "tools/audit_portable_ridge_query_support.py"), *paths, *flags]
            first = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(first.stdout)["queries_sha256"], flags[-1])
            Path(paths[-1]).write_bytes(Path(paths[-1]).read_bytes() + b"\n")
            second = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertEqual(second.stdout, "")
            self.assertIn("SHA-256 mismatch", second.stderr)


if __name__ == "__main__":
    unittest.main()
