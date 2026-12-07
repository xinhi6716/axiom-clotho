"""Sparse qualified ordinal captures constrain counts without delivering rows."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

from tools.audit_wgfmu_retrieval_delivery import audit


class TestNativeOrdinalExtent(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "axes": [{"axis_id": "raw", "available_length": 8,
                      "required_ranges": [[0, 8]]}],
            "requests": [
                {"call_id": "head", "axis_id": "raw", "first_index": 0, "requested_rows": 4},
                {"call_id": "tail", "axis_id": "raw", "first_index": 4, "requested_rows": 8},
            ],
            "require_attempt_identity": True, "require_call_evidence": True,
            "require_invoked_request": True, "require_native_return_count": True,
            "require_point_ordinals": True, "acquisition_context_sha256": "a" * 64,
        }

    def run_case(self, mask, count, *, ordered=True, alter_capture=lambda row: row,
                 alter_native=lambda row: row, alter_points=lambda obj: obj,
                 alter_responses=lambda rows: rows, alter_plan=lambda plan: plan,
                 alter_response_object=lambda obj: obj, alter_native_object=lambda obj: obj,
                 alter_availability=None):
        plan = deepcopy(self.plan)
        if not ordered:
            del plan["require_point_ordinals"]
        encode = lambda obj: json.dumps(obj, sort_keys=True).encode()
        digest = lambda raw: sha256(raw).hexdigest()
        plan = alter_plan(plan)
        planned = encode(plan)
        pin = {"acquisition_context_sha256": plan["acquisition_context_sha256"],
               "frozen_plan_sha256": digest(planned)}
        head = {"call_id": "head", "axis_id": "raw", "attempt_id": "h"}
        tail = {"call_id": "tail", "axis_id": "raw", "attempt_id": "t"}
        points = [
            {**head, "native_index": i, **({"call_row_ordinal": i} if ordered else {})}
            for i in range(4)
        ]
        points.extend(
            alter_capture({**tail, "native_index": 4 + i,
                           **({"call_row_ordinal": i} if ordered else {})})
            for i in reversed(range(4)) if mask & (1 << i)
        )
        observed = encode(alter_response_object({**pin, "responses": alter_responses([
            {**head, "first_returned_index": 0, "returned_rows": 4, "status": "RETRIEVED"},
        ])}))
        captured = encode(alter_points({**pin, "rows": points}))
        native = encode(alter_native_object({**pin, "results": [
            {**head, "outcome": "OK", "native_returned_rows": 4,
             "invoked_request": {"first_index": 0, "requested_rows": 4}},
            alter_native({**tail, "outcome": "RANGE_CLIPPED", "native_returned_rows": count,
                          "invoked_request": {"first_index": 4, "requested_rows": 8}}),
        ]}))
        availability = (None if alter_availability is None else encode(
            alter_availability({**pin, "axes": [{"axis_id": "raw", "available_length": 8}]})))
        return audit(planned, digest(planned), observed, digest(observed),
                     point_ledger=captured, point_ledger_sha256=digest(captured),
                     native_status_ledger=native, native_status_ledger_sha256=digest(native),
                     axis_availability_ledger=availability,
                     axis_availability_ledger_sha256=digest(availability) if availability else None)

    def test_all_sparse_masks_respect_ordinal_extent_without_delivery(self):
        for mask in range(16):
            for count in range(6):
                with self.subTest(mask=mask, count=count):
                    report = self.run_case(mask, count)
                    # Ground truth for bounds: any ordinal outside the declaration
                    # is impossible, even if the earlier slots were never captured.
                    impossible_capture = any(mask & (1 << i) for i in range(count, 4))
                    size = mask.bit_count()
                    self.assertEqual(report["native_return_count_lower_bound_conflicts"],
                                     [["tail", size, count]] if count < size else [])
                    self.assertEqual(report["native_return_count_ordinal_extent_conflicts"],
                                     [["tail", mask.bit_length(), count]]
                                     if impossible_capture and count >= size else [])
                    self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                     [["tail", 4, count]] if count > 4 else [])
                    self.assertEqual(report["missing_responses"], ["tail"])
                    self.assertEqual(report["uncovered_required_ranges"], {"raw": [[4, 8]]})
                    self.assertEqual(report["verified_clipping"], [])
                    self.assertEqual(report["status"], "HOLD")

    def test_ordinal_conflict_needs_frozen_qualification(self):
        report = self.run_case(8, 1, ordered=False)
        self.assertNotIn("native_return_count_ordinal_extent_conflicts", report)
        self.assertEqual(report["native_return_count_lower_bound_conflicts"], [])
        for settings in (
            {"alter_capture": lambda p: {**p, "attempt_id": "other"}},
            {"alter_capture": lambda p: {**p, "call_row_ordinal": 2}},
            {"alter_capture": lambda p: {**p, "axis_id": "other"}},
            {"alter_capture": lambda p: {**p, "native_index": 8}},
            {"alter_native": lambda p: {**p, "outcome": "ERROR"}},
            {"alter_native": lambda p: {**p, "invoked_request":
                                       {"first_index": 4, "requested_rows": 7}}},
            {"alter_points": lambda obj: {**obj, "acquisition_context_sha256": "b" * 64}},
        ):
            with self.subTest(settings=tuple(settings)):
                report = self.run_case(8, 1, **settings)
                self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
                self.assertEqual(report["uncovered_required_ranges"].get("raw", [])[-1][-1], 8)

    def test_success_label_disagreement_does_not_hide_frozen_count_ceiling(self):
        for requested in (4, 8):
            for status in ("OK", "RANGE_CLIPPED", "ERROR", "OTHER_WARNING"):
                for count in (1, 4, 5):
                    with self.subTest(requested=requested, status=status, count=count):
                        def change_plan(plan):
                            plan["requests"][1]["requested_rows"] = requested
                            return plan

                        report = self.run_case(
                            8, count, alter_plan=change_plan,
                            alter_native=lambda row: {**row, "outcome": status,
                                                      "invoked_request": {"first_index": 4,
                                                                          "requested_rows": requested}},
                        )
                        success = status in ("OK", "RANGE_CLIPPED")
                        expected = "OK" if requested == 4 else "RANGE_CLIPPED"
                        self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                         [["tail", 4, count]] if success and count > 4 else [])
                        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"],
                                         [["tail", 4, count]] if status == expected and count < 4 else [])
                        self.assertEqual(report["native_status_mismatches"], [])
                        self.assertEqual(report["native_return_count_mismatches"], [])
                        self.assertEqual(report["missing_responses"], ["tail"])
                        self.assertEqual(report["verified_clipping"], [])
                        self.assertEqual(report["uncovered_required_ranges"], {"raw": [[4, 8]]})
                        self.assertEqual(report["status"], "HOLD")

    def test_frozen_native_success_label_does_not_hide_sparse_lower_bounds(self):
        for requested in (4, 8):
            expected = "OK" if requested == 4 else "RANGE_CLIPPED"
            other = "RANGE_CLIPPED" if requested == 4 else "OK"
            for frozen in (False, True):
                for reported in (expected, other, "ERROR", "OTHER_WARNING"):
                    for mask, count in ((9, 1), (8, 1), (8, 4)):
                        for stale in (False, True):
                            with self.subTest(requested=requested, frozen=frozen, reported=reported,
                                              mask=mask, count=count, stale=stale):
                                def plan_change(plan):
                                    plan["requests"][1]["requested_rows"] = requested
                                    return self.freeze_attempts(plan) if frozen else plan

                                report = self.run_case(
                                    mask, count, alter_plan=plan_change,
                                    alter_capture=lambda row: {**row, "attempt_id": "stale"}
                                    if stale else row,
                                    alter_native=lambda row: {
                                        **row, "outcome": reported,
                                        "invoked_request": {"first_index": 4,
                                                            "requested_rows": requested},
                                    },
                                )
                                valid = not stale and (reported == expected or
                                                       (frozen and reported == other))
                                self.assertEqual(report["native_return_count_lower_bound_conflicts"],
                                                 [["tail", 2, 1]] if valid and mask == 9 else [])
                                self.assertEqual(
                                    report["native_return_count_ordinal_extent_conflicts"],
                                    [["tail", 4, 1]] if valid and mask == 8 and count == 1 else [])
                                self.assertEqual(report["native_return_count_mismatches"], [])
                                self.assertEqual(report["native_status_mismatches"], [])
                                self.assertEqual(report["missing_responses"], ["tail"])
                                self.assertEqual(report["uncovered_required_ranges"],
                                                 {"raw": [[4, 8]]})
                                self.assertEqual(report["verified_clipping"], [])
                                self.assertEqual(report["status"], "HOLD")

    def test_frozen_count_ceiling_does_not_use_invalid_point_ledger_binding(self):
        for key in ("acquisition_context_sha256", "frozen_plan_sha256"):
            for role, option in (("point", "alter_points"),
                                 ("responses", "alter_response_object"),
                                 ("native_status", "alter_native_object")):
                for count in (1, 4, 5):
                    with self.subTest(key=key, role=role, count=count):
                        report = self.run_case(8, count, **{
                            option: lambda obj: {**obj, key: "b" * 64},
                        })
                        self.assertEqual(report["evidence_context_mismatches"], {role: [key]})
                        self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                         [["tail", 4, 5]] if role == "point" and count == 5 else [])
                        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
                        self.assertEqual(report["native_return_count_lower_bound_conflicts"], [])
                        self.assertEqual(report["verified_clipping"], [])
                        self.assertEqual(report["uncovered_required_ranges"], {"raw": [[0, 8]]})
                        self.assertEqual(report["status"], "HOLD")

    def test_existing_projection_compares_exactly_instead(self):
        report = self.run_case(8, 1, alter_responses=lambda rows: rows + [{
            "call_id": "tail", "axis_id": "raw", "attempt_id": "t",
            "first_returned_index": 4, "returned_rows": 4, "status": "RETRIEVED",
        }])
        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
        self.assertEqual(report["native_return_count_mismatches"], [["tail", 4, 1]])
        self.assertEqual(report["uncovered_required_ranges"], {"raw": [[4, 8]]})

    def test_present_projection_cannot_hide_independent_frozen_ceiling(self):
        for projected in (4, 5, None):
            for native in (4, 5):
                for status in ("RANGE_CLIPPED", "OK"):
                    for qualified in (False, True):
                        with self.subTest(projected=projected, native=native,
                                          status=status, qualified=qualified):
                            report = self.run_case(
                                15, native,
                                alter_responses=lambda rows: rows + [{
                                    "call_id": "tail", "axis_id": "raw", "attempt_id": "t",
                                    "first_returned_index": 4 if projected else None,
                                    "returned_rows": projected or 0,
                                    "status": "RETRIEVED" if projected else "FAILED",
                                }],
                                alter_native=lambda row: {
                                    **row, "outcome": status,
                                    "invoked_request": {"first_index": 4,
                                                        "requested_rows": 8 if qualified else 9},
                                },
                            )
                            self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                             [["tail", 4, 5]] if qualified and native == 5 else [])
                            self.assertEqual(report["native_return_count_mismatches"],
                                             [["tail", projected, native]]
                                             if projected and projected != native else [])
                            self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
                            self.assertEqual(report["native_return_count_lower_bound_conflicts"], [])
                            delivered = projected == native == 4 and qualified and status == "RANGE_CLIPPED"
                            self.assertEqual(report["verified_clipping"],
                                             [["tail", 8, 4]] if delivered else [])
                            self.assertEqual(report["uncovered_required_ranges"],
                                             {} if delivered else {"raw": [[4, 8]]})

    @staticmethod
    def freeze_attempts(plan):
        plan["require_frozen_attempt_ids"] = True
        for req, token in zip(plan["requests"], ("h", "t"), strict=True):
            req["expected_attempt_id"] = token
        return plan

    def test_frozen_attempt_pin_catches_unplanned_retry_in_either_or_all_ledgers(self):
        for frozen in (False, True):
            for mutation in range(8):
                with self.subTest(frozen=frozen, changed_roles=mutation):
                    token = lambda bit: "unplanned-retry" if mutation & bit else "t"
                    report = self.run_case(
                        15, 4,
                        alter_plan=self.freeze_attempts if frozen else lambda p: p,
                        alter_capture=lambda row: {**row, "attempt_id": token(1)},
                        alter_native=lambda row: {**row, "attempt_id": token(2)},
                        alter_responses=lambda rows: rows + [
                            {"call_id": "tail", "axis_id": "raw", "attempt_id": token(4),
                             "first_returned_index": 4, "returned_rows": 4,
                             "status": "RETRIEVED"},
                        ],
                    )
                    if frozen:
                        self.assertEqual(
                            report["frozen_attempt_identity_mismatches"],
                            [["tail", role, "t", ["unplanned-retry"]]
                             for bit, role in ((2, "native_status"), (1, "point"),
                                               (4, "responses")) if mutation & bit])
                    else:
                        self.assertNotIn("frozen_attempt_identity_mismatches", report)
                    if mutation in (0, 7):
                        # In particular, three agree when they all describe the
                        # same retry. Agreement alone does not pin identity.
                        self.assertEqual(report["conflicting_attempt_identities"], [])
                    held = mutation != 0 and (frozen or mutation != 7)
                    self.assertEqual(report["status"], "HOLD" if held else "PASS")
                    self.assertEqual(report["uncovered_required_ranges"],
                                     {"raw": [[4, 8]]} if held else {})

    def test_frozen_native_count_ceiling_depends_on_its_own_qualified_attempt(self):
        def response(token):
            return {"call_id": "tail", "axis_id": "raw", "attempt_id": token,
                    "first_returned_index": 4, "returned_rows": 4, "status": "RETRIEVED"}

        def altered_native(obj, bad):
            if bad == "native-context":
                return {**obj, "acquisition_context_sha256": "b" * 64}
            if bad == "native-reuse":
                return {**obj, "results": [{**obj["results"][0], "attempt_id": "t"},
                                             obj["results"][1]]}
            if bad == "native-missing":
                row = {k: v for k, v in obj["results"][1].items() if k != "attempt_id"}
                return {**obj, "results": [obj["results"][0], row]}
            return obj

        for frozen in (False, True):
            for bad in ("none", "point-token", "response-token", "response-context",
                        "native-token", "native-context", "native-reuse", "native-missing"):
                for count in (4, 5):
                    with self.subTest(frozen=frozen, bad=bad, count=count):
                        report = self.run_case(
                            15, count, alter_plan=self.freeze_attempts if frozen else lambda p: p,
                            alter_capture=lambda row: {**row, "attempt_id": "retry"}
                            if bad == "point-token" else row,
                            alter_native=lambda row: {**row, "attempt_id": "retry"}
                            if bad == "native-token" else row,
                            alter_responses=lambda rows: rows + [
                                response("retry" if bad == "response-token" else "t")],
                            alter_response_object=lambda obj: {**obj, "acquisition_context_sha256": "b" * 64}
                            if bad == "response-context" else obj,
                            alter_native_object=lambda obj: altered_native(obj, bad),
                        )
                        qualified = bad == "none" or (frozen and bad in {
                            "point-token", "response-token", "response-context",
                        })
                        self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                         [["tail", 4, 5]] if qualified and count == 5 else [])
                        self.assertEqual(report["native_return_count_mismatches"],
                                         [["tail", 4, 5]] if count == 5 and (
                                             not frozen or bad in {"none", "point-token"}) else [])
                        self.assertEqual(report["status"], "PASS" if bad == "none" and count == 4
                                         else "HOLD")
                        self.assertEqual(report["native_return_count_lower_bound_conflicts"], [])

    def test_invocation_ceiling_remains_when_available_span_is_unqualified(self):
        def plan_with_availability(plan, frozen):
            plan["require_axis_availability"] = True
            return self.freeze_attempts(plan) if frozen else plan

        def change_availability(obj, mode):
            if mode == "different-length":
                obj["axes"][0]["available_length"] = 3
            elif mode == "stale-context":
                obj["acquisition_context_sha256"] = "b" * 64
            return obj

        def change_native(p, mode):
            if mode == "retry":
                p["attempt_id"] = "retry"
            elif mode == "invocation":
                p["invoked_request"]["requested_rows"] = 7
            elif mode == "warning":
                p["outcome"] = "OTHER_WARNING"
            return p

        for avail in ("missing", "different-length", "stale-context", "matching"):
            for fault in ("none", "retry", "invocation", "warning"):
                for count in (4, 5, 8, 9):
                    with self.subTest(availability=avail, native=fault, count=count):
                        report = self.run_case(
                            8, count, alter_plan=lambda p: plan_with_availability(p, True),
                            alter_availability=None if avail == "missing" else
                            lambda obj: change_availability(obj, avail),
                            alter_native=lambda p: change_native(p, fault))
                        self.assertEqual(report["native_return_count_upper_bound_conflicts"],
                                         [["tail", 4, count]]
                                         if avail == "matching" and fault == "none" and count > 4
                                         else [])
                        self.assertEqual(report["native_return_count_invocation_ceiling_conflicts"],
                                         [["tail", 8, count]]
                                         if avail != "matching" and fault == "none" and count > 8
                                         else [])
                        self.assertEqual(report["missing_responses"], ["tail"])
                        self.assertEqual(report["verified_clipping"], [])
                        self.assertEqual(report["status"], "HOLD")
        legacy = self.run_case(8, 9, alter_plan=lambda p: plan_with_availability(p, False))
        self.assertNotIn("native_return_count_invocation_ceiling_conflicts", legacy)
        self.assertEqual(legacy["native_return_count_upper_bound_conflicts"], [])

    def test_frozen_expectations_must_be_valid_complete_and_unique(self):
        def options(plan, remove=None, token="t"):
            plan = self.freeze_attempts(plan)
            if remove == "require_attempt_identity":
                for key in ("require_invoked_request", "require_native_return_count", remove):
                    del plan[key]
            elif remove:
                del plan["requests"][1][remove]
            else:
                plan["requests"][1]["expected_attempt_id"] = token
            return plan
        for mutation in (
            {"remove": "require_attempt_identity"}, {"remove": "expected_attempt_id"},
            {"token": "h"}, {"token": 1}, {"token": "not one token"},
        ):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.run_case(15, 4, alter_plan=lambda p: options(p, **mutation))

    def test_frozen_parent_retry_cannot_certify_native_only_count_bound(self):
        report = self.run_case(
            8, 1, alter_plan=self.freeze_attempts,
            alter_capture=lambda row: {**row, "attempt_id": "unplanned-retry"},
            alter_native=lambda row: {**row, "attempt_id": "unplanned-retry"},
        )
        self.assertEqual(report["conflicting_attempt_identities"], [])
        self.assertEqual(report["frozen_attempt_identity_mismatches"], [
            ["tail", "native_status", "t", ["unplanned-retry"]],
            ["tail", "point", "t", ["unplanned-retry"]],
        ])
        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
        self.assertEqual(report["uncovered_required_ranges"], {"raw": [[4, 8]]})

    def test_stale_projection_cannot_mask_a_separately_frozen_count_lower_bound(self):
        def response(rows, mode):
            return rows + [{"call_id": "tail", "axis_id": "raw",
                            "attempt_id": "stale" if mode == "retry" else "t",
                            "first_returned_index": 4, "returned_rows": 4 if mode == "matching" else 3,
                            "status": "RETRIEVED"}]

        for frozen in (False, True):
            for projection in ("matching", "retry", "stale-context", "reused"):
                for fault in ("none", "capture-retry", "capture-plan", "capture-reused",
                              "native-retry", "native-context"):
                    with self.subTest(frozen=frozen, projection=projection, fault=fault):
                        def edit_response(obj):
                            if projection == "reused":
                                obj["responses"][0]["attempt_id"] = "t"
                            if projection == "stale-context":
                                obj["acquisition_context_sha256"] = "b" * 64
                            return obj

                        def edit_points(obj):
                            if fault == "capture-reused":
                                obj["rows"][0]["attempt_id"] = "t"
                            return obj

                        altered_capture = {
                            "capture-retry": {"attempt_id": "wrong"},
                            "capture-plan": {"call_row_ordinal": 2},
                        }.get(fault, {})
                        report = self.run_case(
                            8, 1, alter_plan=self.freeze_attempts if frozen else lambda p: p,
                            alter_capture=lambda row: {**row, **altered_capture},
                            alter_native=lambda row: {**row, "attempt_id": "wrong"}
                            if fault == "native-retry" else row,
                            alter_native_object=lambda obj: {**obj, "acquisition_context_sha256": "b" * 64}
                            if fault == "native-context" else obj,
                            alter_responses=lambda rows: response(rows, projection),
                            alter_response_object=edit_response, alter_points=edit_points,
                        )
                        proves = frozen and projection != "matching" and fault == "none"
                        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"],
                                         [["tail", 4, 1]] if proves else [])
                        self.assertEqual(report["native_return_count_mismatches"],
                                         [["tail", 4 if projection == "matching" else 3, 1]]
                                         if not frozen or (projection == "matching" and
                                                           fault not in {"native-retry", "native-context"})
                                         else [])
                        self.assertFalse(report["verified_clipping"])
                        self.assertEqual(report["status"], "HOLD")
                        self.assertEqual(report["uncovered_required_ranges"]["raw"][-1][-1], 8)

    def test_independent_frozen_capture_lower_bound_does_not_need_available_span(self):
        def setup_plan(plan, frozen):
            plan["require_axis_availability"] = True
            return self.freeze_attempts(plan) if frozen else plan

        def availability(obj, mode):
            if mode == "different-length":
                obj["axes"][0]["available_length"] = 3
            elif mode == "stale-context":
                obj["acquisition_context_sha256"] = "b" * 64
            return obj

        for frozen in (False, True):
            for avail in ("missing", "different-length", "stale-context", "matching"):
                for fault in ("none", "capture-attempt", "capture-span", "native-invocation"):
                    for mask, count in ((9, 1), (8, 1), (8, 4)):
                        with self.subTest(frozen=frozen, avail=avail, fault=fault,
                                          mask=mask, count=count):
                            report = self.run_case(
                                mask, count, alter_plan=lambda p: setup_plan(p, frozen),
                                alter_availability=None if avail == "missing" else
                                lambda obj: availability(obj, avail),
                                alter_capture=lambda p: {**p, **{
                                    "capture-attempt": {"attempt_id": "retry"},
                                    "capture-span": {"native_index": 8},
                                }.get(fault, {})},
                                alter_native=lambda p: {**p, "invoked_request": {
                                    "first_index": 4, "requested_rows": 7}}
                                if fault == "native-invocation" else p,
                            )
                            proves = fault == "none" and (frozen or avail == "matching")
                            self.assertEqual(report["native_return_count_lower_bound_conflicts"],
                                             [["tail", 2, 1]] if proves and mask == 9 else [])
                            self.assertEqual(report["native_return_count_ordinal_extent_conflicts"],
                                             [["tail", 4, 1]] if proves and (mask, count) == (8, 1)
                                             else [])
                            self.assertEqual(report["native_return_count_upper_bound_conflicts"], [])
                            self.assertEqual(report["native_return_count_mismatches"], [])
                            self.assertEqual(report["missing_responses"], ["tail"])
                            self.assertEqual(report["verified_clipping"], [])
                            self.assertEqual(report["status"], "HOLD")

    def test_frozen_capture_lower_bound_survives_shape_invalid_projection(self):
        for frozen in (False, True):
            for shape in ("matching", "wrong-start", "short", "wrong-axis", "failed"):
                for bad_capture in (False, True):
                    with self.subTest(frozen=frozen, shape=shape, bad_capture=bad_capture):
                        def projected(rows):
                            row = dict(call_id="tail", axis_id="raw", attempt_id="t",
                                       first_returned_index=4, returned_rows=4, status="RETRIEVED")
                            row.update({
                                "wrong-start": {"first_returned_index": 3},
                                "short": {"returned_rows": 1},
                                "wrong-axis": {"axis_id": "not-raw"},
                                "failed": {"first_returned_index": None, "returned_rows": 0,
                                           "status": "FAILED"},
                            }.get(shape, {}))
                            return rows + [row]
                        report = self.run_case(
                            8, 1, alter_plan=self.freeze_attempts if frozen else lambda p: p,
                            alter_responses=projected,
                            alter_capture=lambda p: {**p, "native_index": 8} if bad_capture else p,
                        )
                        proves = frozen and not bad_capture and shape in (
                            "wrong-start", "short", "wrong-axis")
                        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"],
                                         [["tail", 4, 1]] if proves else [])
                        self.assertFalse(report["verified_clipping"])
                        self.assertEqual(report["status"], "HOLD")

    def test_independent_native_count_comparison_requires_matching_projection_and_invocation(self):
        for frozen in (False, True):
            for shape in ("matching", "wrong-start", "short", "wrong-axis", "wrong-invocation",
                          "wrong-success"):
                for native_count in (1, 4):
                    with self.subTest(frozen=frozen, shape=shape, native_count=native_count):
                        projection = dict(call_id="tail", axis_id="raw", attempt_id="t",
                                          first_returned_index=4, returned_rows=4, status="RETRIEVED")
                        projection.update({
                            "wrong-start": {"first_returned_index": 3},
                            "short": {"returned_rows": 3},
                            "wrong-axis": {"axis_id": "other"},
                        }.get(shape, {}))
                        native_change = {
                            "wrong-invocation": {"invoked_request": {"first_index": 3,
                                                                   "requested_rows": 8}},
                            "wrong-success": {"outcome": "ERROR"},
                        }.get(shape, {})
                        out = self.run_case(
                            15, native_count,
                            alter_plan=self.freeze_attempts if frozen else lambda p: p,
                            alter_responses=lambda rows: rows + [projection],
                            alter_native=lambda row: dict(row, **native_change))
                        projected_count = projection["returned_rows"]
                        self.assertEqual(out["native_return_count_mismatches"],
                                         [["tail", projected_count, native_count]]
                                         if projected_count != native_count and
                                         (not frozen or shape == "matching") else [])
                        proves_lower = frozen and shape in {"wrong-start", "short", "wrong-axis"}
                        self.assertEqual(out["native_return_count_lower_bound_conflicts"],
                                         [["tail", 4, native_count]]
                                         if proves_lower and native_count < 4 else [])
                        delivered = shape == "matching" and native_count == 4
                        self.assertEqual(out["status"], "PASS" if delivered else "HOLD")
                        self.assertEqual(out["uncovered_required_ranges"],
                                         {} if delivered else {"raw": [[4, 8]]})
