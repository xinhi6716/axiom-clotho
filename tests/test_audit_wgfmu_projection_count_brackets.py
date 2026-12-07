"""Audit independently scoped return-count assertions without inferring delivery."""
import hashlib
import json
import unittest

from tools.audit_wgfmu_retrieval_delivery import audit


def frozen(obj):
    raw = json.dumps(obj, sort_keys=True).encode()
    return raw, hashlib.sha256(raw).hexdigest()


class ProjectionCountBrackets(unittest.TestCase):
    def run_case(self, lower=None, upper=None, count=4, *, projected=False,
                 bracket_change=None, native_change=None, bracket_binding=None,
                 native_binding=None, mutate_bounds=None, legacy=False,
                 omit_brackets=False, wrong_pin=False, capture_mask=None,
                 ordered=False, capture_change=None, omit_native=False,
                 omit_invocation=False, require_availability=False, native_head_change=None,
                 observed_availability=None, availability_change=None, availability_binding=None,
                 bracket_head=False):
        plan = {
            "acquisition_context_sha256": "a" * 64,
            "require_call_evidence": True,
            "require_attempt_identity": True,
            "require_frozen_attempt_ids": True,
            "require_axis_source_binding": True,
            "require_invoked_request": True,
            "require_native_return_count": True,
            "axes": [{"axis_id": "raw", "available_length": 8,
                      "axis_source_sha256": "b" * 64, "required_ranges": [[0, 8]]}],
            "requests": [
                {"call_id": "head", "axis_id": "raw", "first_index": 0,
                 "requested_rows": 4, "expected_attempt_id": "h"},
                {"call_id": "tail", "axis_id": "raw", "first_index": 4,
                 "requested_rows": 8, "expected_attempt_id": "t"},
            ],
        }
        if require_availability:
            plan["require_axis_availability"] = True
        if ordered:
            plan["require_point_ordinals"] = True
        if legacy:
            del plan["require_frozen_attempt_ids"]
            for request in plan["requests"]:
                del request["expected_attempt_id"]
        p, p_sha = frozen(plan)
        binding = {"acquisition_context_sha256": "a" * 64, "frozen_plan_sha256": p_sha}
        common = {"axis_id": "raw", "axis_source_sha256": "b" * 64}
        head = {**common, "call_id": "head", "attempt_id": "h"}
        tail = {**common, "call_id": "tail", "attempt_id": "t"}
        tail_return = {**tail, "outcome": "RANGE_CLIPPED", "native_returned_rows": count,
                       "invoked_request": {"first_index": 4, "requested_rows": 8}}
        if native_change is not None:
            tail_return.update(native_change)
        if count is None:
            del tail_return["native_returned_rows"]
        if omit_invocation:
            del tail_return["invoked_request"]
        statuses, statuses_sha = frozen({**binding, **(native_binding or {}), "results": [
            {**head, "outcome": "OK", "native_returned_rows": 4,
             "invoked_request": {"first_index": 0, "requested_rows": 4},
             **(native_head_change or {})},
            tail_return,
        ]})
        projection = [{**head, "first_returned_index": 0, "returned_rows": 4,
                       "status": "RETRIEVED"}]
        def point_row(base, begin, i):
            return {**base, "native_index": begin+i,
                    **({"call_row_ordinal": i} if ordered else {})}
        points = [point_row(head, 0, i) for i in range(4)]
        if projected:
            projection.append({**tail, "first_returned_index": 4, "returned_rows": 4,
                               "status": "RETRIEVED"})
        mask = capture_mask if capture_mask is not None else 15 if projected else 0
        points.extend({**point_row(tail, 4, i), **(capture_change or {})}
                      for i in range(4) if mask & (1<<i))
        rows, rows_sha = frozen({**binding, "responses": projection})
        point, point_sha = frozen({**binding, "rows": points})
        bracket = dict(head if bracket_head else tail)
        if lower is not None:
            bracket["min_returned_rows"] = lower
        if upper is not None:
            bracket["max_returned_rows"] = upper
        bracket.update(bracket_change or {})
        brackets, brackets_sha = frozen({**binding, **(bracket_binding or {}),
            "bounds": mutate_bounds(bracket) if mutate_bounds else [bracket]})
        axis_receipt = axis_pin = None
        if observed_availability is not None:
            axis_receipt, axis_pin = frozen({**binding, **(availability_binding or {}),
                "axes": [{**common, "available_length": observed_availability,
                          **(availability_change or {})}]})
        return audit(p, p_sha, rows, rows_sha, point_ledger=point,
                     point_ledger_sha256=point_sha,
                     native_status_ledger=None if omit_native else statuses,
                     native_status_ledger_sha256=None if omit_native else statuses_sha,
                     axis_availability_ledger=axis_receipt,
                     axis_availability_ledger_sha256=axis_pin,
                     projection_count_ledger=None if omit_brackets else brackets,
                     projection_count_ledger_sha256=None if omit_brackets else
                     "c" * 64 if wrong_pin else brackets_sha)

    def test_inclusive_and_one_sided_support_against_literal_sets(self):
        # Independent finite enumeration of all declared sets on the fixture's range.
        for lower in (None, 0, 1, 2, 3, 4):
            for upper in (None, 0, 1, 2, 3, 4):
                if ((lower is None and upper is None) or
                        (lower is not None and upper is not None and lower > upper)):
                    continue
                worlds = {value for value in range(5) if
                          (lower is None or value >= lower) and
                          (upper is None or value <= upper)}
                for count in range(5):
                    result = self.run_case(lower, upper, count)
                    self.assertEqual(result["projection_count_bracket_conflicts"],
                                     [] if count in worlds else [["tail", lower, upper, count]])
                    self.assertEqual(result["missing_responses"], ["tail"])
                    self.assertEqual(result["uncovered_required_ranges"], {"raw": [[4, 8]]})
                    self.assertEqual(result["verified_clipping"], [])
                    self.assertEqual(result["status"], "HOLD")

    def test_partial_brackets_can_veto_but_never_fill_projection(self):
        compatible = self.run_case(2, 4, projected=True)
        self.assertEqual(compatible["status"], "PASS")
        self.assertEqual(compatible["verified_clipping"], [["tail", 8, 4]])
        self.assertEqual(compatible["projection_count_bracket_conflicts"], [])
        incompatible = self.run_case(upper=3, projected=True)
        self.assertEqual(incompatible["status"], "HOLD")
        self.assertEqual(incompatible["projection_count_bracket_conflicts"], [["tail", None, 3, 4]])
        self.assertEqual(incompatible["native_return_count_mismatches"], [])
        self.assertEqual(incompatible["uncovered_required_ranges"], {"raw": [[4, 8]]})
        self.assertEqual(incompatible["verified_clipping"], [])
        legacy = self.run_case(omit_brackets=True, projected=True)
        self.assertEqual(legacy["status"], "PASS")
        self.assertNotIn("projection_count_bracket_conflicts", legacy)

    def test_wrong_bracket_scope_does_not_veto_otherwise_verified_rows(self):
        cases = [
            {"bracket_change": {"axis_id": "elsewhere"}},
            {"bracket_change": {"attempt_id": "retry"}},
            {"bracket_change": {"axis_source_sha256": "c" * 64}},
            {"bracket_binding": {"acquisition_context_sha256": "c" * 64}},
            {"bracket_binding": {"frozen_plan_sha256": "c" * 64}},
            {"mutate_bounds": lambda b: [b, {**b, "call_id": "foreign"}]},
        ]
        for options in cases:
            with self.subTest(options=options):
                result = self.run_case(upper=3, projected=True, **options)
                self.assertEqual(result["projection_count_bracket_conflicts"], [])
                self.assertEqual(result["verified_clipping"], [["tail", 8, 4]])
                self.assertEqual(result["status"], "HOLD")
                self.assertTrue(result["projection_count_binding_mismatches"] or
                                result["unqualified_projection_count_brackets"])

    def test_does_not_compare_wrong_native_identity_or_failed_count(self):
        for options in (
            {"native_change": {"attempt_id": "retry"}},
            {"native_change": {"axis_id": "elsewhere"}},
            {"native_change": {"axis_source_sha256": "c" * 64}},
            {"native_change": {"outcome": "ERROR"}},
            {"native_change": {"outcome": "OTHER_WARNING"}},
            {"native_change": {"invoked_request": {"first_index": 4, "requested_rows": 6}}},
            {"native_binding": {"frozen_plan_sha256": "c" * 64}},
        ):
            with self.subTest(options=options):
                result = self.run_case(upper=3, **options)
                self.assertEqual(result["projection_count_bracket_conflicts"], [])
                self.assertEqual(result["uncovered_required_ranges"],
                                 {"raw": [[0 if "native_binding" in options else 4, 8]]})

    def test_qualified_sparse_capture_contradicts_upper_even_without_native_or_projection(self):
        for mask in range(16):
            for upper in range(6):
                for ordered in (False, True):
                    with self.subTest(mask=mask, upper=upper, ordered=ordered):
                        got = self.run_case(upper=upper, capture_mask=mask,
                                            ordered=ordered, omit_native=True)
                        n = sum(1 for i in range(4) if mask & (1<<i))
                        depth = max([i+1 for i in range(4) if mask & (1<<i)]+[0]) if ordered else n
                        self.assertEqual(got["projection_upper_vs_captured_extent_conflicts"],
                            [["tail", upper, n, depth]] if upper < depth else [])
                        self.assertEqual(got["projection_count_bracket_conflicts"], [])
                        self.assertEqual(got["verified_clipping"], [])
                        self.assertEqual(got["missing_responses"], ["tail"])

    def test_capture_upper_comparison_needs_qualified_capture_and_qualified_upper(self):
        for options in (
            {"capture_change": {"attempt_id": "retry"}},
            {"capture_change": {"axis_source_sha256": "c"*64}},
            {"capture_change": {"call_row_ordinal": 0}},
            {"bracket_change": {"attempt_id": "retry"}},
            {"bracket_binding": {"frozen_plan_sha256": "c"*64}},
        ):
            with self.subTest(options=options):
                got = self.run_case(upper=1, capture_mask=8, ordered=True,
                                    omit_native=True, **options)
                self.assertEqual(got["projection_upper_vs_captured_extent_conflicts"], [])
        got = self.run_case(lower=1, capture_mask=8, ordered=True, omit_native=True)
        self.assertEqual(got["projection_upper_vs_captured_extent_conflicts"], [])

    def test_lower_bound_above_actual_invocation_ceiling_without_exact_count(self):
        key = "projection_lower_vs_invocation_ceiling_conflicts"
        for lower in range(12):
            for count in (None, 4, 9):
                for outcome in ("OK", "RANGE_CLIPPED", "ERROR", "OTHER_WARNING"):
                    with self.subTest(lower=lower, count=count, outcome=outcome):
                        got = self.run_case(lower, count=count, require_availability=True,
                                            native_change={"outcome": outcome})
                        self.assertEqual(got[key], [["tail", lower, 8]] if lower > 8 else [])
                        self.assertEqual(got["projection_count_bracket_conflicts"],
                            [["tail", lower, None, count]]
                            if count is not None and count < lower and
                            outcome in {"OK", "RANGE_CLIPPED"} else [])
                        self.assertEqual(got["missing_responses"], ["tail"])
                        self.assertEqual(got["verified_clipping"], [])
                        self.assertEqual(got["missing_axis_availability"], ["raw"])

    def test_invocation_ceiling_cannot_use_planned_or_unqualified_arguments(self):
        key = "projection_lower_vs_invocation_ceiling_conflicts"
        cases = [
            {"omit_native": True},
            {"omit_invocation": True},
            {"native_change": {"attempt_id": "retry"}},
            {"native_change": {"axis_source_sha256": "c" * 64}},
            {"native_change": {"axis_id": "other"}},
            {"native_change": {"invoked_request": {"first_index": 3, "requested_rows": 8}}},
            {"native_change": {"invoked_request": {"first_index": 4, "requested_rows": 7}}},
            {"native_binding": {"frozen_plan_sha256": "c" * 64}},
            {"native_head_change": {"attempt_id": "t"}},
            {"bracket_change": {"attempt_id": "retry"}},
            {"bracket_binding": {"acquisition_context_sha256": "c" * 64}},
        ]
        for settings in cases:
            with self.subTest(settings=settings):
                result = self.run_case(lower=10, count=None, **settings)
                self.assertEqual(result[key], [])
        result = self.run_case(upper=10, count=None)
        self.assertEqual(result[key], [])
        self.assertNotIn(key, self.run_case(omit_brackets=True))

    def test_observed_clipped_ceiling_is_stricter_without_an_exact_count(self):
        clipped = "projection_lower_vs_observed_clipped_ceiling_conflicts"
        requested = "projection_lower_vs_invocation_ceiling_conflicts"
        for lower in range(11):
            for observed in (None, 7, 8, 9):
                for outcome in ("OK", "RANGE_CLIPPED", "ERROR", "OTHER_WARNING"):
                    with self.subTest(lower=lower, observed=observed, outcome=outcome):
                        got = self.run_case(lower, count=None, require_availability=True,
                                            observed_availability=observed,
                                            native_change={"outcome": outcome})
                        self.assertEqual(got[clipped],
                                        [["tail", lower, 4]] if observed == 8 and lower > 4 else [])
                        self.assertEqual(got[requested], [["tail", lower, 8]] if lower > 8 else [])
                        self.assertEqual(got["projection_count_bracket_conflicts"], [])
                        self.assertEqual(got["verified_clipping"], [])
                        self.assertEqual(got["missing_responses"], ["tail"])

    def test_clipped_ceiling_requires_qualified_sources_and_actual_clipping(self):
        key = "projection_lower_vs_observed_clipped_ceiling_conflicts"
        cases = [
            {"availability_change": {"axis_source_sha256": "c" * 64}},
            {"availability_change": {"axis_id": "other"}},
            {"availability_binding": {"frozen_plan_sha256": "c" * 64}},
            {"availability_binding": {"acquisition_context_sha256": "c" * 64}},
            {"omit_invocation": True},
            {"native_change": {"attempt_id": "retry"}},
            {"native_change": {"axis_source_sha256": "c" * 64}},
            {"bracket_change": {"attempt_id": "retry"}},
            {"bracket_head": True},
        ]
        for settings in cases:
            with self.subTest(settings=settings):
                got = self.run_case(lower=5, count=None, require_availability=True,
                                    observed_availability=8, **settings)
                self.assertEqual(got[key], [])
        got = self.run_case(upper=5, count=None, require_availability=True,
                            observed_availability=8)
        self.assertEqual(got[key], [])
        self.assertNotIn(key, self.run_case(omit_brackets=True))

    def test_malformed_brackets_fail_closed(self):
        for options in (
            {}, {"lower": 4, "upper": 3}, {"lower": True}, {"upper": -1},
            {"bracket_change": {"min_returned_rows": None}},
            {"upper": 3, "mutate_bounds": lambda b: [b, b]},
            {"upper": 3, "legacy": True}, {"upper": 3, "wrong_pin": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_case(**options)


if __name__ == "__main__":
    unittest.main()
