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
                 alter_responses=lambda rows: rows):
        plan = deepcopy(self.plan)
        if not ordered:
            del plan["require_point_ordinals"]
        encode = lambda obj: json.dumps(obj, sort_keys=True).encode()
        digest = lambda raw: sha256(raw).hexdigest()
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
        observed = encode({**pin, "responses": alter_responses([
            {**head, "first_returned_index": 0, "returned_rows": 4, "status": "RETRIEVED"},
        ])})
        captured = encode(alter_points({**pin, "rows": points}))
        native = encode({**pin, "results": [
            {**head, "outcome": "OK", "native_returned_rows": 4,
             "invoked_request": {"first_index": 0, "requested_rows": 4}},
            alter_native({**tail, "outcome": "RANGE_CLIPPED", "native_returned_rows": count,
                          "invoked_request": {"first_index": 4, "requested_rows": 8}}),
        ]})
        return audit(planned, digest(planned), observed, digest(observed),
                     point_ledger=captured, point_ledger_sha256=digest(captured),
                     native_status_ledger=native, native_status_ledger_sha256=digest(native))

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

    def test_existing_projection_compares_exactly_instead(self):
        report = self.run_case(8, 1, alter_responses=lambda rows: rows + [{
            "call_id": "tail", "axis_id": "raw", "attempt_id": "t",
            "first_returned_index": 4, "returned_rows": 4, "status": "RETRIEVED",
        }])
        self.assertEqual(report["native_return_count_ordinal_extent_conflicts"], [])
        self.assertEqual(report["native_return_count_mismatches"], [["tail", 4, 1]])
        self.assertEqual(report["uncovered_required_ranges"], {"raw": [[4, 8]]})
