import copy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import audit_joint_passive_source_constraints as audit


IDS = (("a"*64), ("b"*64), ("c"*64))
ROWS = ([1, 1, 0], [0, 1, 1], [1, 0, 1])
FAMILIES = tuple(c*64 for c in "def")


def packet(value):
    raw = json.dumps(value, sort_keys=True).encode()
    return raw, sha256(raw).hexdigest()


def run(plan, observed):
    return audit.audit(*packet(plan), *packet(observed))


def case():
    p = {"context_sha256": "0"*64,
         "primitives": [{"name": name, "bounds": ["-1/2", "1/2"]} for name in "xyz"],
         "receipt_rows": dict(zip(IDS, copy.deepcopy(ROWS))),
         "target": {"signed_row": [1, 1, 1], "observed": "7/8",
                    "independent_residual_bounds": ["-1/16", "1/16"]}}
    r = {"context_sha256": p["context_sha256"],
         "observations": {k: {"signed_row": list(row), "bounds": ["-1/2", "1/2"]}
                          for k, row in zip(IDS, ROWS)}}
    return p, r


def repeated_family_case():
    p, r = case()
    new_id = "1"*64
    rows = dict(zip((*IDS, new_id), ([1, 0], [1, 0], [0, 1], [1, -1])))
    p["primitives"] = [{"name": name, "bounds": [0, 1]} for name in "xy"]
    p["receipt_rows"] = rows
    p["target"] = {"signed_row": [-1, -1], "observed": -1,
                   "independent_residual_bounds": [0, 0]}
    p["family_fault_policy"] = {
        "max_faulty_families": 1,
        "receipt_families": {IDS[0]: FAMILIES[0], IDS[1]: FAMILIES[0],
                             IDS[2]: FAMILIES[1], new_id: None},
    }
    bands = (["3/4", 1], ["3/4", 1], ["1/2", 1], ["-1/4", "1/4"])
    r["observations"] = {key: {"signed_row": row, "bounds": band}
                         for (key, row), band in zip(rows.items(), bands)}
    return p, r


class JointPassiveAudit(unittest.TestCase):
    def test_joint_signed_constraints_can_certify_when_any_pair_cannot(self):
        p, r = case()
        full = run(p, r)
        self.assertEqual(full["status"], "PASS")
        self.assertEqual(full["direction"], "POSITIVE")
        self.assertEqual(full["coupled_error_bounds"], ["-3/4", "3/4"])
        self.assertEqual(full["contrast_bounds"], ["1/16", "27/16"])
        for key, s in (("witness_lo", "-1/4"), ("witness_hi", "1/4")):
            self.assertEqual(full[key], dict.fromkeys("xyz", s))

        for deleted in IDS:
            pp, rr = copy.deepcopy((p, r))
            del pp["receipt_rows"][deleted]
            del rr["observations"][deleted]
            u = run(pp, rr)
            self.assertEqual(u["coupled_error_bounds"], ["-1", "1"])
            self.assertEqual(u["contrast_bounds"][0], "-3/16")
            self.assertEqual(u["status"], "HOLD")

    def test_orientation_and_context_must_match_before_any_scoring(self):
        p, r = case()
        r["observations"][IDS[-1]]["signed_row"] = [1, 0, -1]
        reported = run(p, r)
        self.assertEqual(reported["signed_row_mismatches"], [IDS[-1]])
        self.assertNotIn("contrast_bounds", reported)
        p["receipt_rows"][IDS[-1]] = [1, 0, -1]
        self.assertEqual(run(p, r)["contrast_bounds"][0], "-3/16")
        self.assertEqual(run(p, r)["status"], "HOLD")

        old = r["observations"].pop(IDS[-1])
        r["observations"]["3"*64] = old
        r["context_sha256"] = "5"*64
        mismatch = run(p, r)
        self.assertIs(mismatch["context_matches"], False)
        self.assertEqual(mismatch["missing"], [IDS[-1]])
        self.assertEqual(mismatch["unexpected"], ["3"*64])
        self.assertNotIn("witness_hi", mismatch)

    def test_singleton_empty_and_zero_touch_not_direction(self):
        p, r = case()
        for v in r["observations"].values():
            v["bounds"] = [0, 0]
        p["target"] = {"signed_row": [1, 1, 1], "observed": "-1/8",
                       "independent_residual_bounds": ["-1/8", 0]}
        out = run(p, r)
        self.assertEqual(out["vertices"], 1)
        self.assertEqual(out["contrast_bounds"], ["-1/8", "0"])
        self.assertEqual(out["status"], "HOLD")
        p["target"]["observed"] = "-1/4"
        self.assertEqual(run(p, r)["direction"], "NEGATIVE")
        r["observations"][IDS[1]]["bounds"] = [2, 2]
        out = run(p, r)
        self.assertEqual(out["reason"], "EMPTY_FEASIBLE_SET")
        self.assertNotIn("coupled_error_bounds", out)

    def test_one_dimensional_solver_matches_analytic_intersection(self):
        endpoints = [(x, y) for x in (-2, 0, 1) for y in (0, 1, 2) if x <= y]
        for (box, band, k, a) in product(endpoints, endpoints, (-3, -1, 1, 2), (-2, 1)):
            p, r = case()
            p["primitives"] = [{"name": "x", "bounds": list(box)}]
            p["receipt_rows"] = {IDS[0]: [k]}
            p["target"] = {"signed_row": [a], "observed": 0,
                           "independent_residual_bounds": [0, 0]}
            r["observations"] = {IDS[0]: {"signed_row": [k], "bounds": list(band)}}
            divided = sorted(Fraction(x, k) for x in band)
            lo, hi = max(box[0], divided[0]), min(box[1], divided[1])
            out = run(p, r)
            if lo > hi:
                self.assertEqual(out["reason"], "EMPTY_FEASIBLE_SET")
            else:
                expected = [str(x) for x in sorted((a*lo, a*hi))]
                self.assertEqual(out["coupled_error_bounds"], expected)
                for w, value in zip(("witness_lo", "witness_hi"), expected):
                    f = Fraction(out[w]["x"])
                    self.assertTrue(lo <= f <= hi)
                    self.assertEqual(a*f, Fraction(value))

    def test_duplicate_forged_and_oversize_inputs_are_rejected(self):
        p, r = case()
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            audit.audit(*packet(p), packet(r)[0]+b" ", packet(r)[1])
        raw = b'{"foo": 1, "foo": 0}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.audit(raw, sha256(raw).hexdigest(), *packet(r))
        p["receipt_rows"] = {p["context_sha256"]: [1, 2, 3]}
        with self.assertRaisesRegex(ValueError, "aliases"):
            run(p, r)
        p, r = case()
        p["primitives"] += p["primitives"]
        with self.assertRaisesRegex(ValueError, "one to four"):
            run(p, r)

    def test_overlapping_fault_branches_reuse_solves_not_feasibility(self):
        p, r = case()
        p["family_fault_policy"] = {"max_faulty_families": 1,
                                    "receipt_families": dict(zip(IDS, FAMILIES))}
        # Impose conflicting signed bands only in some branches.
        r["observations"][IDS[0]]["bounds"] = ["3/4", 1]
        r["observations"][IDS[1]]["bounds"] = [-1, "-3/4"]
        raw_vertices = audit._vertices
        with patch.object(audit, "_linear_candidate", wraps=audit._linear_candidate) as solve:
            actual = run(p, r)
            shared_solves = solve.call_count
        with (patch.object(audit, "_linear_candidate", wraps=audit._linear_candidate) as solve,
              patch.object(audit, "_vertices",
                           side_effect=lambda b, d, **_: raw_vertices(b, d))):
            expected = run(p, r)
            separate_solves = solve.call_count
        self.assertEqual(actual, expected)
        self.assertGreater(actual["family_fault_evidence"]["feasible_drop_sets"], 0)
        self.assertLess(actual["family_fault_evidence"]["feasible_drop_sets"], 3)
        self.assertLess(shared_solves, separate_solves)

    def test_fault_budget_counts_physical_families_not_retranscribed_rows(self):
        p, r = repeated_family_case()
        robust = run(p, r)
        self.assertEqual(robust["status"], "HOLD")
        self.assertEqual(robust["contrast_bounds"], ["-1/4", "1"])
        self.assertEqual(robust["contrast_width"], "5/4")
        self.assertEqual(robust["witness_hi"], {"x": "1/4", "y": "1/2"})
        self.assertEqual(robust["witness_hi_dropped_family_sha256"], [FAMILIES[0]])
        self.assertEqual(robust["family_fault_evidence"]["feasible_drop_sets"], 2)
        self.assertEqual([branch["contrast_bounds"] for branch in
                          robust["family_fault_evidence"]["drop_sets"]],
                         [["-1/4", "1"], ["1/4", "1"]])

        # This externally wrong grouping can certify the wrong robust claim.
        p["family_fault_policy"]["receipt_families"][IDS[1]] = FAMILIES[2]
        naive = run(p, r)
        self.assertEqual(naive["status"], "PASS")
        self.assertEqual(naive["contrast_bounds"], ["1/4", "1"])

    def test_grouped_solver_matches_analytic_families(self):
        p, r = repeated_family_case()
        for a, b, d in product(range(5), repeat=3):
            a, b, d = (Fraction(v, 4) for v in (a, b, d))
            for k in IDS[:2]:
                r["observations"][k]["bounds"] = [str(a), 1]
            r["observations"][IDS[2]]["bounds"] = [str(b), 1]
            r["observations"]["1"*64]["bounds"] = [str(-d), str(d)]
            f = lambda q: q + max(0, q-d)
            lower = min(f(a), f(b))-1
            actual = run(p, r)
            self.assertEqual(actual["contrast_bounds"], [str(lower), "1"])
            self.assertEqual(actual["contrast_components"], [[str(lower), "1"]])
            self.assertEqual(actual["direction"], "POSITIVE" if lower > 0 else None)

    def test_signed_union_keeps_gaps_and_closed_touching_boundaries(self):
        p, r = case()
        p["primitives"] = [{"name": "x", "bounds": [-2, 2]}]
        p["receipt_rows"] = {key: [1] for key in IDS}
        p["target"] = {"signed_row": [1], "observed": 0,
                       "independent_residual_bounds": [0, 0]}
        p["family_fault_policy"] = {"max_faulty_families": 1,
            "receipt_families": dict(zip(IDS, (*FAMILIES[:2], None)))}
        r["observations"] = {key: {"signed_row": [1], "bounds": band}
                             for key, band in zip(IDS, ([-2, -1], [1, 2], [-2, 2]))}
        out = run(p, r)
        self.assertEqual(out["contrast_components"], [["-2", "-1"], ["1", "2"]])
        self.assertEqual(out["reason"], "DIRECTION_VARIES_BY_FAMILY")
        r["observations"][IDS[0]]["bounds"] = [-2, 0]
        r["observations"][IDS[1]]["bounds"] = [0, 2]
        out = run(p, r)
        self.assertEqual(out["contrast_components"], [["-2", "2"]])
        self.assertEqual(out["reason"], "ZERO_NOT_EXCLUDED")
        # A contradictory protected row cannot be removed.
        r["observations"][IDS[2]]["bounds"] = [3, 4]
        out = run(p, r)
        self.assertEqual(out["reason"], "EMPTY_FEASIBLE_SET")
        self.assertEqual(out["family_fault_evidence"]["feasible_drop_sets"], 0)
        self.assertNotIn("direction", out)
        self.assertNotIn("coupled_error_bounds", out)

    def test_maximal_drop_sets_cover_smaller_fault_counts(self):
        p, r = case()
        legacy = run(p, r)
        p["family_fault_policy"] = {"max_faulty_families": 0,
                                    "receipt_families": dict(zip(IDS, FAMILIES))}
        self.assertEqual(run(p, r)["contrast_bounds"], legacy["contrast_bounds"])
        p["family_fault_policy"]["max_faulty_families"] = 2
        out = run(p, r)
        self.assertEqual(out["coupled_error_bounds"], ["-1", "1"])
        self.assertEqual(out["contrast_components"], [["-3/16", "31/16"]])
        self.assertEqual(out["family_fault_evidence"]["feasible_drop_sets"], 3)
        self.assertTrue(all(len(x["dropped_family_sha256"]) == 2
                            for x in out["family_fault_evidence"]["drop_sets"]))

    def test_group_policy_rejects_unfrozen_roster_and_never_waives_missing_receipt(self):
        p, r = repeated_family_case()
        del r["observations"][IDS[0]]
        self.assertEqual(run(p, r)["reason"], "FROZEN_RECEIPTS_MISMATCH")
        policy = p["family_fault_policy"]
        for limit in (True, -1, 3):
            policy["max_faulty_families"] = limit
            with self.assertRaisesRegex(ValueError, "family-fault budget"):
                run(p, r)
        policy["max_faulty_families"] = 1
        policy["receipt_families"][IDS[0]] = IDS[1]
        with self.assertRaisesRegex(ValueError, "family identity aliases"):
            run(p, r)
        del policy["receipt_families"][IDS[0]]
        with self.assertRaisesRegex(ValueError, "family roster"):
            run(p, r)

    def test_receipt_must_bind_exact_plan_not_just_context_and_signed_rows(self):
        for fixture in (case, repeated_family_case):
            plan, observed = fixture()
            plan["require_receipt_plan_binding"] = True
            missing = run(plan, observed)
            self.assertTrue(missing["binding_missing"])
            self.assertNotIn("contrast_bounds", missing)
            observed["analysis_plan_sha256"] = packet(plan)[1]
            matched = run(plan, observed)
            self.assertTrue(matched["declared_analysis_plan_matches"])
            self.assertIn("contrast_bounds", matched)
            revised = copy.deepcopy(plan)
            revised["target"]["observed"] = 10
            changed = run(revised, observed)
            self.assertEqual(changed["reason"], "FROZEN_ANALYSIS_PLAN_BINDING_NOT_CERTIFIED")
            self.assertFalse(changed["binding_missing"])
            self.assertNotIn("contrast_bounds", changed)
            self.assertNotIn("family_fault_evidence", changed)
            observed["analysis_plan_sha256"] = packet(revised)[1]
            self.assertIn("contrast_bounds", run(revised, observed))
            observed["analysis_plan_sha256"] = False
            with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
                run(revised, observed)
            revised["require_receipt_plan_binding"] = 1
            with self.assertRaisesRegex(ValueError, "must be true"):
                run(revised, observed)

    def test_observed_target_enclosure_not_nominal_point_controls_direction(self):
        plan, receipt = case()
        self.assertEqual(run(plan, receipt)["contrast_bounds"], ["1/16", "27/16"])
        del plan["target"]["observed"]
        plan["target"]["observed_bounds"] = ["13/16", 1]
        got = run(plan, receipt)
        self.assertEqual(got["status"], "HOLD")
        self.assertEqual(got["contrast_bounds"], ["0", "29/16"])
        self.assertEqual(got["observed_bounds"], ["13/16", "1"])
        plan["target"]["observed"] = 1
        with self.assertRaises(ValueError):
            run(plan, receipt)
        del plan["target"]["observed"]
        plan["target"]["observed_bounds"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "reversed interval"):
            run(plan, receipt)

    def test_observation_enclosure_can_bridge_family_components(self):
        plan, receipt = case()
        plan["primitives"] = [{"name": "x", "bounds": [-2, 2]}]
        plan["receipt_rows"] = {key: [1] for key in IDS}
        plan["family_fault_policy"] = {"max_faulty_families": 1,
            "receipt_families": dict(zip(IDS, (*FAMILIES[:2], None)))}
        receipt["observations"] = {key: {"signed_row": [1], "bounds": band}
            for key, band in zip(IDS, ([-2, -1], [1, 2], [-2, 2]))}
        plan["target"] = {"signed_row": [1], "observed_bounds": [-1, 1],
                          "independent_residual_bounds": [0, 0]}
        out = run(plan, receipt)
        self.assertEqual(out["contrast_components"], [["-3", "3"]])
        self.assertEqual(out["reason"], "ZERO_NOT_EXCLUDED")
        bounds = [branch["contrast_bounds"] for branch in out["family_fault_evidence"]["drop_sets"]]
        self.assertCountEqual(bounds, [["-3", "0"], ["0", "3"]])
        plan["target"]["observed_bounds"] = ["-7/8", "7/8"]
        self.assertEqual(run(plan, receipt)["contrast_components"],
                         [["-23/8", "-1/8"], ["1/8", "23/8"]])

    def test_frozen_plan_accepts_opposite_realized_observations_without_rewrite(self):
        p, r = case()
        p["require_receipt_plan_binding"] = True
        del p["target"]["observed"]
        role = "f"*64
        p["target"]["observation_role_sha256"] = role
        p_raw, plan_sha = packet(p)
        r["analysis_plan_sha256"] = plan_sha

        missing = run(p, r)
        self.assertTrue(missing["target_observation_missing"])
        self.assertEqual(missing["reason"], "FROZEN_TARGET_ROLE_NOT_CERTIFIED")
        self.assertNotIn("contrast_bounds", missing)

        realized = r["target_observation"] = {"observation_role_sha256": role,
                                               "observed": "7/8"}
        positive = audit.audit(p_raw, plan_sha, *packet(r))
        self.assertEqual(positive["target_observation_role_sha256"], role)
        self.assertEqual(positive["contrast_bounds"], ["1/16", "27/16"])
        self.assertEqual(positive["direction"], "POSITIVE")
        realized["observed"] = "-7/8"
        negative = audit.audit(p_raw, plan_sha, *packet(r))
        self.assertEqual(negative["contrast_bounds"], ["-27/16", "-1/16"])
        self.assertEqual(negative["direction"], "NEGATIVE")
        self.assertEqual(negative["plan_sha256"], positive["plan_sha256"])
        self.assertNotEqual(negative["receipt_sha256"], positive["receipt_sha256"])

        realized["observation_role_sha256"] = "8"*64
        wrong = run(p, r)
        self.assertEqual(wrong["reason"], "FROZEN_TARGET_ROLE_NOT_CERTIFIED")
        self.assertFalse(wrong["target_observation_missing"])
        self.assertNotIn("contrast_bounds", wrong)
        realized["observation_role_sha256"] = role
        del realized["observed"]
        realized["observed_bounds"] = ["-1", "-13/16"]
        self.assertEqual(run(p, r)["contrast_bounds"], ["-29/16", "0"])
        self.assertEqual(run(p, r)["observed_bounds"], ["-1", "-13/16"])
        self.assertEqual(run(p, r)["status"], "HOLD")
        del r["analysis_plan_sha256"]
        self.assertEqual(run(p, r)["reason"], "FROZEN_ANALYSIS_PLAN_BINDING_NOT_CERTIFIED")

    def test_receipt_target_cannot_alias_another_role_or_coexist_with_nominal_target(self):
        p, r = repeated_family_case()
        p["target"]["observation_role_sha256"] = "8"*64
        with self.assertRaisesRegex(ValueError, "requires exact plan binding"):
            run(p, r)
        p["require_receipt_plan_binding"] = True
        with self.assertRaisesRegex(ValueError, "unexpected plan or receipt fields"):
            run(p, r)
        del p["target"]["observed"]
        for alias in (IDS[0], p["context_sha256"], FAMILIES[0]):
            p["target"]["observation_role_sha256"] = alias
            r["analysis_plan_sha256"] = packet(p)[1]
            with self.assertRaisesRegex(ValueError, "aliases"):
                run(p, r)
        p["target"]["observation_role_sha256"] = "8"*64
        r["analysis_plan_sha256"] = packet(p)[1]
        r["target_observation"] = {"observation_role_sha256": "8"*64,
                                   "observed_bounds": ["-5/4", "-1"]}
        robust = run(p, r)
        self.assertEqual(robust["contrast_components"], [["-1/2", "1"]])
        self.assertEqual(robust["reason"], "ZERO_NOT_EXCLUDED")
        r["target_observation"]["observed"] = -1
        with self.assertRaisesRegex(ValueError, "unexpected plan or receipt fields"):
            run(p, r)

    def test_independent_origin_ledger_rejects_same_capture_under_distinct_target_role(self):
        p, r = case()
        p["require_receipt_plan_binding"] = True
        role = "f"*64
        del p["target"]["observed"]
        p["target"]["observation_role_sha256"] = role
        r["analysis_plan_sha256"] = packet(p)[1]
        r["target_observation"] = {"observation_role_sha256": role, "observed": "7/8"}
        # The distinct role alone can label repackaged calibration evidence
        # and authorize a strict direction. It does not verify source.
        self.assertEqual(run(p, r)["direction"], "POSITIVE")

        p["require_observation_origin_binding"] = True
        r["analysis_plan_sha256"] = packet(p)[1]
        calibration = dict(zip(IDS, ("1"*64, "1"*64, "2"*64)))
        distinct = "3"*64
        for key, origin in calibration.items():
            r["observations"][key]["acquisition_sha256"] = origin
        target = r["target_observation"]
        target["acquisition_sha256"] = distinct
        ledger = {"analysis_plan_sha256": r["analysis_plan_sha256"],
                  "context_sha256": p["context_sha256"],
                  "calibration_acquisitions": calibration.copy(),
                  "target": dict(target)}
        def check():
            raw, pin = packet(ledger)
            return audit.audit(*packet(p), *packet(r), origin_raw=raw, origin_sha=pin)
        signal = check()
        self.assertEqual(signal["direction"], "POSITIVE")
        self.assertEqual(signal["origin_ledger_sha256"], packet(ledger)[1])
        self.assertEqual(signal["target_acquisition_sha256"], distinct)
        self.assertEqual(run(p, r)["reason"], "ORIGIN_LEDGER_MISSING")

        target["acquisition_sha256"] = calibration[IDS[0]]
        self.assertEqual(check()["reason"], "FROZEN_OBSERVATION_ORIGINS_MISMATCH")
        ledger["target"]["acquisition_sha256"] = target["acquisition_sha256"]
        out = check()
        self.assertEqual(out["reason"], "TARGET_ORIGIN_REUSES_CALIBRATION_OR_DECLARATION")
        self.assertNotIn("direction", out)
        self.assertNotIn("contrast_bounds", out)

        target["acquisition_sha256"] = distinct
        ledger["target"]["acquisition_sha256"] = distinct
        target["observed"] = "-7/8"
        self.assertEqual(check()["reason"], "FROZEN_OBSERVATION_ORIGINS_MISMATCH")
        target["observed"] = "7/8"
        ledger["target"].pop("observed")
        ledger["target"]["observed_bounds"] = ["0.875", "7/8"]
        self.assertEqual(check()["status"], "PASS")
        r["observations"][IDS[2]]["acquisition_sha256"] = "4"*64
        self.assertEqual(check()["reason"], "FROZEN_OBSERVATION_ORIGINS_MISMATCH")
        r["observations"][IDS[2]]["acquisition_sha256"] = calibration[IDS[2]]
        ledger["analysis_plan_sha256"] = "5"*64
        self.assertEqual(check()["reason"], "FROZEN_ORIGIN_LEDGER_DOMAIN_MISMATCH")

    def test_shared_calibration_capture_cannot_consume_two_family_slots(self):
        p, r = case()
        a, b = IDS[:2]
        f, g = FAMILIES[:2]
        p["primitives"] = [{"name": "x", "bounds": [0, 1]}]
        p["receipt_rows"] = {a: [1], b: [1]}
        p["family_fault_policy"] = {"max_faulty_families": 1,
                                    "receipt_families": {a: f, b: g}}
        p["require_receipt_plan_binding"] = True
        p["target"] = {"signed_row": [1], "observation_role_sha256": "f"*64,
                       "independent_residual_bounds": [0, 0]}
        r["observations"] = {k: {"signed_row": [1], "bounds": [0, 0]} for k in (a, b)}
        r["target_observation"] = {"observation_role_sha256": "f"*64, "observed": "1/2"}
        r["analysis_plan_sha256"] = packet(p)[1]
        # One failed capture can invalidate both retranscriptions, but
        # unlabeled acquisition lineage makes either row seem to survive.
        self.assertEqual(run(p, r)["direction"], "POSITIVE")

        p["require_observation_origin_binding"] = True
        calibration = {a: "1"*64, b: "1"*64}
        r["target_observation"]["acquisition_sha256"] = "3"*64
        def check():
            for key, acquisition in calibration.items():
                r["observations"][key]["acquisition_sha256"] = acquisition
            r["analysis_plan_sha256"] = packet(p)[1]
            ledger = {"analysis_plan_sha256": r["analysis_plan_sha256"],
                      "context_sha256": p["context_sha256"],
                      "calibration_acquisitions": calibration,
                      "target": r["target_observation"]}
            raw, pin = packet(ledger)
            return audit.audit(*packet(p), *packet(r), origin_raw=raw, origin_sha=pin)

        for assignment in (g, None):
            p["family_fault_policy"]["receipt_families"][b] = assignment
            out = check()
            self.assertEqual(out["reason"], "CALIBRATION_ORIGIN_SPLIT_ACROSS_FAULT_FAMILIES")
            self.assertEqual(out["split_acquisition_sha256"], [calibration[a]])
            self.assertNotIn("direction", out)
            self.assertNotIn("contrast_bounds", out)
        p["family_fault_policy"]["receipt_families"][b] = f
        out = check()
        self.assertEqual(out["reason"], "ZERO_NOT_EXCLUDED")
        self.assertEqual(out["contrast_components"], [["-1/2", "1/2"]])

        calibration[b] = "2"*64
        p["family_fault_policy"]["receipt_families"][b] = g
        self.assertEqual(check()["direction"], "POSITIVE")
        calibration[b] = calibration[a]
        p["family_fault_policy"]["max_faulty_families"] = 0
        self.assertEqual(check()["direction"], "POSITIVE")

    def test_origin_ledger_bad_pin_and_unsupported_opt_in_fail_closed(self):
        p, r = case()
        raw, pin = packet({})
        with self.assertRaisesRegex(ValueError, "opted-in plans"):
            audit.audit(*packet(p), *packet(r), origin_raw=raw, origin_sha=pin)
        p["require_observation_origin_binding"] = True
        with self.assertRaisesRegex(ValueError, "receipt-sourced"):
            run(p, r)
        p["require_receipt_plan_binding"] = True
        del p["target"]["observed"]
        role = "f"*64
        p["target"]["observation_role_sha256"] = role
        r["analysis_plan_sha256"] = packet(p)[1]
        for key in IDS:
            r["observations"][key]["acquisition_sha256"] = "1"*64
        r["target_observation"] = {"observation_role_sha256": role,
                                   "acquisition_sha256": "2"*64, "observed": 1}
        with tempfile.TemporaryDirectory() as tmp:
            pp, rp, op = (Path(tmp)/x for x in ("p", "r", "o"))
            for file, obj in ((pp,p), (rp,r), (op,{})):
                file.write_bytes(packet(obj)[0])
            argv = [sys.executable, audit.__file__, str(pp), str(rp),
                    "--plan-sha256", packet(p)[1], "--receipt-sha256", packet(r)[1]]
            self.assertEqual(subprocess.run(argv, capture_output=True).returncode, 1)
            bad = subprocess.run([*argv, "--origin-ledger", str(op),
                                  "--origin-ledger-sha256", "9"*64], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad.stdout)

    def test_cli_verifies_both_files_and_uses_distinct_exit_codes(self):
        p, r = case()
        cli = Path(audit.__file__)
        with tempfile.TemporaryDirectory() as tmp:
            p_path, r_path = Path(tmp)/"plan.json", Path(tmp)/"receipt.json"
            def cli_run():
                p_raw, ps = packet(p)
                r_raw, rs = packet(r)
                p_path.write_bytes(p_raw)
                r_path.write_bytes(r_raw)
                args = [sys.executable, str(cli), str(p_path), str(r_path),
                        "--plan-sha256", ps, "--receipt-sha256", rs]
                return subprocess.run(args, text=True, capture_output=True)
            outcome = cli_run()
            self.assertEqual(outcome.returncode, 0, outcome.stderr)
            self.assertEqual(json.loads(outcome.stdout)["direction"], "POSITIVE")
            del r["observations"][IDS[0]]
            self.assertEqual(cli_run().returncode, 1)
            p["target"]["observed"] = True
            self.assertEqual(cli_run().returncode, 2)


if __name__ == "__main__":
    unittest.main()
