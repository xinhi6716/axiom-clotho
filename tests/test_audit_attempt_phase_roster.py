import contextlib
from fractions import Fraction
import hashlib
import io
import json
from unittest import TestCase
from unittest.mock import patch

from tools import audit_attempt_phase_roster as module


def receipt(start, end, outcome, phases=()):
    return {
        "clock": "DECLARED_COMMON_MONOTONIC_SECONDS",
        "attempt_window_s": [str(start), str(end)],
        "terminal_outcome": outcome,
        "phase_records": [
            [str(i), kind, str(lo), str(hi)]
            for i, (kind, lo, hi) in enumerate(phases)
        ],
    }


class AttemptPhaseRosterTests(TestCase):
    def test_overlaps_are_within_attempt_and_attempt_seconds_are_additive(self):
        data = {"initiated_attempt_ids": ["x", "y"], "receipts": {
            "x": receipt("0.1", "4.1", "timeout", [
                ("write", "0.1", "2.1"), ("write", "1.1", "3.1"), ("read", "2.1", "3.1")]),
            "y": receipt("0.1", "4.1", "success", [("read", "1.1", "4.1")]),
        }}
        out = module.audit(data)
        self.assertEqual(out["initiated_attempts"], 2)
        self.assertTrue(out["complete_for_declared_roster"])
        self.assertEqual(out["observed_terminal_outcome_counts"],
                         {"timeout": 1, "success": 1, "aborted": 0, "failed": 0, "unknown": 0})
        self.assertEqual(out["mean_observed_elapsed_per_initiated_attempt_s"], "4")
        self.assertEqual(out["observed_attempt_seconds"], {
            "elapsed": "8", "any_recorded_phase": "6", "unclassified": "2",
            "multiple_phase_kinds": "1", "multiple_phase_records": "2",
            "raw_sum_of_phase_record_durations": "8",
        })
        self.assertEqual(out["observed_union_by_phase_attempt_seconds"]["write"], "3")
        self.assertEqual(out["observed_union_by_phase_attempt_seconds"]["read"], "4")
        self.assertEqual(out["observed_exclusive_partitions"], [
            {"active_phases": [], "attempt_seconds": "2"},
            {"active_phases": ["read"], "attempt_seconds": "3"},
            {"active_phases": ["read", "write"], "attempt_seconds": "1"},
            {"active_phases": ["write"], "attempt_seconds": "2"},
        ])

    def test_missing_is_not_recorded_unknown_or_zero_elapsed(self):
        data = {"initiated_attempt_ids": ["missing-first", "unknown", "missing-last"],
                "receipts": {"unknown": receipt("-2", "-0.5", "unknown")}}
        out = module.audit(data)
        self.assertEqual(out["initiated_attempts"], 3)
        self.assertEqual(out["attempts_with_receipts"], 1)
        self.assertEqual(out["observed_terminal_outcome_counts"]["unknown"], 1)
        self.assertEqual(out["missing_receipt_attempt_ids"], ["missing-first", "missing-last"])
        self.assertEqual(out["observed_attempt_seconds"]["unclassified"], "3/2")
        self.assertIsNone(out["mean_observed_elapsed_per_initiated_attempt_s"])
        self.assertFalse(out["complete_for_declared_roster"])

    def test_invalid_metadata_or_receipt_is_not_silently_dropped(self):
        for roster in [
                {"initiated_attempt_ids": [], "receipts": {}},
                {"initiated_attempt_ids": ["a", "a"], "receipts": {}},
                {"initiated_attempt_ids": ["a b"], "receipts": {}},
                {"initiated_attempt_ids": ["a"], "receipts": {"b": receipt(0, 1, "aborted")}},
                {"initiated_attempt_ids": ["a"], "receipts": {"a": receipt(0, 0, "failed")}},
        ]:
            with self.subTest(roster=roster), self.assertRaises(ValueError):
                module.audit(roster)
        with patch.object(module, "MAX_RECORDS", 0), self.assertRaisesRegex(ValueError, "too many"):
            module.audit({"initiated_attempt_ids": ["a"], "receipts": {
                "a": receipt(0, 1, "aborted", [("read", 0, 1)])}})

    def test_external_pin_is_exact_case_sensitive_and_order_invariant(self):
        pin = hashlib.sha256(b'clotho-phase-attempt-id-set-v1\n["A","a","att:2"]')
        roster = {"initiated_attempt_ids": ["att:2", "a", "A"], "receipts": {}}
        expected = pin.hexdigest()
        self.assertEqual(module.initiated_roster_sha256(roster["initiated_attempt_ids"]), expected)
        for ordering in (["att:2", "a", "A"], ["A", "att:2", "a"]):
            roster["initiated_attempt_ids"] = ordering
            report = module.audit(roster, expected_initiated_ids_sha256=expected)
            self.assertEqual(report["initiated_id_set_pin"], {
                "scheme": "clotho-phase-attempt-id-set-v1", "sha256": expected,
                "scope": "INITIATED_IDS_ONLY_NOT_RECEIPT_CONTENT"})
            self.assertFalse(report["complete_for_declared_roster"])
        self.assertNotIn("initiated_id_set_pin", module.audit(roster))

    def test_shortened_self_consistent_roster_rejected_before_receipts(self):
        pin = module.initiated_roster_sha256(["success", "timeout"])
        shortened = {"initiated_attempt_ids": ["success"],
                     "receipts": {"success": receipt(0, 1, "success")}}
        self.assertTrue(module.audit(shortened)["complete_for_declared_roster"])
        with patch.object(module, "audit_attempt") as inspect_receipt:
            with self.assertRaisesRegex(ValueError, "does not match"):
                module.audit(shortened, expected_initiated_ids_sha256=pin)
            inspect_receipt.assert_not_called()
        for invalid in (pin.upper(), "", pin + "0", 123):
            with self.subTest(pin=invalid), self.assertRaisesRegex(ValueError, "lowercase"):
                module.audit(shortened, expected_initiated_ids_sha256=invalid)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            module.initiated_roster_sha256(["success", "success"])

    def test_cli_pinned_mismatch_is_exit_two_no_report(self):
        shortened = {"initiated_attempt_ids": ["a"], "receipts": {"a": receipt(0, 1, "failed")}}
        for roster_ids, code in ((["a"], 0), (["a", "b"], 2)):
            with patch.object(module.Path, "open", return_value=io.BytesIO(json.dumps(shortened).encode())), \
                 contextlib.redirect_stdout(io.StringIO()) as out, \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                pin = module.initiated_roster_sha256(roster_ids)
                self.assertEqual(module.main(["roster.json", "--expected-initiated-ids-sha256", pin]), code)
                self.assertEqual(bool(out.getvalue()), code == 0)
                self.assertEqual(bool(err.getvalue()), code == 2)

    def test_exact_integer_cell_oracle_across_roster(self):
        import random
        rng = random.Random(12)
        for _ in range(300):
            data = {"initiated_attempt_ids": [], "receipts": {}}
            expected_parts = {}
            expected_mixed_records = 0
            for index in range(rng.randrange(1, 10)):
                name = f"a{index}"
                data["initiated_attempt_ids"].append(name)
                start, end = rng.randrange(-3, 3), rng.randrange(4, 9)
                phases = []
                for _ in range(rng.randrange(9)):
                    lo, hi = sorted(rng.sample(range(start, end + 1), 2))
                    phases.append((rng.choice(["write", "read", "verify"]), lo, hi))
                data["receipts"][name] = receipt(start, end, rng.choice(sorted(module.OUTCOMES)), phases)
                for point in range(start, end):
                    active = [kind for kind, lo, hi in phases if lo <= point < hi]
                    key = tuple(sorted(set(active)))
                    expected_parts[key] = expected_parts.get(key, 0) + 1
                    expected_mixed_records += len(active) > 1
            out = module.audit(data)
            self.assertEqual({tuple(row["active_phases"]): Fraction(row["attempt_seconds"])
                              for row in out["observed_exclusive_partitions"]}, expected_parts)
            self.assertEqual(Fraction(out["observed_attempt_seconds"]["multiple_phase_records"]),
                             expected_mixed_records)
            self.assertEqual(Fraction(out["observed_attempt_seconds"]["elapsed"]),
                             sum(expected_parts.values()))

    def test_cli_codes_no_partial_stdout_on_invalid_input(self):
        complete = {"initiated_attempt_ids": ["a"], "receipts": {"a": receipt(0, 1, "failed")}}
        incomplete = {"initiated_attempt_ids": ["a"], "receipts": {}}
        for raw, code in (
                (json.dumps(complete).encode(), 0), (json.dumps(incomplete).encode(), 1),
                (b'{"initiated_attempt_ids":["a"],"receipts":{"a":1,"a":2}}', 2),
                (b"x" * 501, 2)):
            with self.subTest(code=code), patch.object(module.Path, "open", return_value=io.BytesIO(raw)), \
                 patch.object(module, "MAX_BYTES", 500), contextlib.redirect_stdout(io.StringIO()) as out, \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(module.main(["roster.json"]), code)
                self.assertEqual(bool(out.getvalue()), code != 2)
                self.assertEqual(bool(err.getvalue()), code == 2)
