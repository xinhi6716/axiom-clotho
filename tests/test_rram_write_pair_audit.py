import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_write_pairs.py"
HEADER = ("chip", "cell", "episode", "transition", "event_index", "kind",
          "voltage_V", "width_s", "conductance_S", "protocol")
ACTION_HEADER = HEADER[:4] + ("protocol", "read_voltage_V", "write_voltage_V", "write_width_s")


def planned(rows):
    return rows[0][:4] + [rows[0][9], rows[0][6], *rows[1][6:8]]


def triplet(chip="chipA", key="t1", start=0):
    identity = [chip, "privateCell", "ep1", key]
    return [
        identity + [start, "pre_read", "0.2", "", "0.00001", "example"],
        identity + [start + 1, "write", "-1.2", "2e-7", "", "example"],
        identity + [start + 2, "post_read", "2e-1", "", "0.000005", "example"],
    ]


class WritePairAudit(unittest.TestCase):
    def run_rows(self, rows, header=HEADER, extra=(), roster=None, actions=None,
                 action_header=ACTION_HEADER):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "input.csv"
            with p.open("w", newline="", encoding="utf-8") as out:
                csv.writer(out).writerows([header, *rows])
            if roster is not None:
                roster_path = Path(tmp) / "roster.csv"
                with roster_path.open("w", newline="", encoding="utf-8") as out:
                    csv.writer(out).writerows([HEADER[:4], *roster])
                extra = (*extra, "--expected-transitions", str(roster_path))
            if actions is not None:
                actions_path = Path(tmp) / "frozen-action-plan.csv"
                with actions_path.open("w", newline="", encoding="utf-8") as out:
                    csv.writer(out).writerows([action_header, *actions])
                extra = (*extra, "--expected-actions", str(actions_path))
            return subprocess.run([sys.executable, str(TOOL), str(p), *extra],
                                  text=True, capture_output=True, check=False)

    def test_interleaved_devices_count_as_declared(self):
        rows = [r for pair in zip(triplet(), triplet("chipB")) for r in pair]
        result = self.run_rows(rows)
        self.assertEqual(result.returncode, 0)
        report = json.loads(result.stdout)
        self.assertEqual(report["eligible_transitions"], 2)
        self.assertEqual(report["eligible_declared_cells"], 2)
        self.assertEqual(report["eligible_declared_chips"], 2)
        self.assertNotIn("privateCell", result.stdout)

    def test_expected_roster_distinguishes_missing_unexpected_and_present_ineligible(self):
        a, b = triplet(), triplet("chipB")
        roster = [b[0][:4], a[0][:4]]  # The roster is an exact set, not capture order.
        self.assertEqual(self.run_rows(a).returncode, 0)
        for captured, expected_exit, counts in (
            (a + b, 0, (0, 0, 0)),
            (a, 1, (1, 0, 0)),
            (a + triplet("chipC"), 1, (1, 1, 0)),
            (a + b[:2], 1, (0, 0, 1)),
            ([], 1, (2, 0, 0)),
        ):
            with self.subTest(counts=counts):
                result = self.run_rows(captured, roster=roster)
                self.assertEqual(result.returncode, expected_exit, result.stderr)
                self.assertNotIn("privateCell", result.stdout)
                self.assertEqual(json.loads(result.stdout)["expected_roster"], {
                    "expected_transitions": 2,
                    "missing_expected_transitions": counts[0],
                    "unexpected_captured_transitions": counts[1],
                    "present_expected_ineligible_transitions": counts[2],
                })
        for bad in ([], [roster[0], roster[0]], [["wrong", "", "three", "four"]]):
            result = self.run_rows(a, roster=bad)
            self.assertEqual(result.returncode, 2)
            self.assertIn("roster", result.stderr)
            self.assertNotIn("privateCell", result.stderr)
            self.assertFalse(result.stdout)

    def test_unexpected_chip_does_not_supply_expected_roster_shared_action(self):
        a, b = triplet(), triplet("chipB")
        expected = [a[0][:4], triplet("chipC")[0][:4]]
        result = self.run_rows(a + b, roster=expected, extra=("--require-shared-action",))
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 1)
        support = report["expected_roster_eligible_coverage"]
        self.assertEqual(support["eligible_expected_transitions"], 1)
        self.assertEqual(support["eligible_expected_chips"], 1)
        self.assertEqual(support["exact_action_coverage"]["multi_chip_strata"], 0)
        self.assertEqual(support["read_condition_coverage"]["multi_chip_strata"], 0)
        unrestricted = self.run_rows(a + b)
        self.assertNotIn("expected_roster_eligible_coverage", json.loads(unrestricted.stdout))

    def test_pairwise_overlap_does_not_supply_a_joint_action_all_chips_can_run(self):
        rows, roster = [], []
        for chip, widths in (("A", ("2e-7", "3e-7")), ("B", ("2e-7", "4e-7")),
                             ("C", ("3e-7", "4e-7"))):
            for index, width in enumerate(widths):
                events = triplet(chip, f"t{index}", index * 3)
                events[1][7] = width
                rows.extend(events)
                roster.append(events[0][:4])
        flag = "--diagnose-joint-chip-support"
        checked = self.run_rows(rows, extra=(flag, "--require-shared-action"))
        self.assertEqual(checked.returncode, 0)
        report = json.loads(checked.stdout)
        self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 3)
        self.assertEqual(report["declared_exact_action_joint_chip_support"]["all_captured_chips"], {
            "declared_chip_denominator": 3,
            "exact_action_strata_by_distinct_chip_count": {"2": 3},
            "exact_action_strata_supported_by_all_declared_chips": 0,
        })

        rows.extend(triplet("C", "t2", 6))  # Now all captured chips do share 2e-7.
        roster.append(rows[-1][:4])
        roster.append(triplet("D")[0][:4])  # D missing; not omitted from the cohort check.
        result = self.run_rows(rows, roster=roster, extra=(flag,))
        self.assertEqual(result.returncode, 1)
        support = json.loads(result.stdout)["declared_exact_action_joint_chip_support"]
        self.assertEqual(support["all_captured_chips"]["exact_action_strata_supported_by_all_declared_chips"], 1)
        self.assertEqual(support["expected_roster_chips"], {
            "declared_chip_denominator": 4,
            "exact_action_strata_by_distinct_chip_count": {"2": 2, "3": 1},
            "exact_action_strata_supported_by_all_declared_chips": 0,
        })

    def test_eligible_chips_with_disjoint_protocols_have_no_shared_strata(self):
        a, b = triplet(), triplet("chipB")
        for row in b:
            row[9] = "different_protocol"
        report = json.loads(self.run_rows(a + b).stdout)
        self.assertEqual(report["eligible_declared_chips"], 2)
        self.assertEqual(report["declared_read_condition_coverage"], {
            "declared_strata": 2, "multi_chip_strata": 0,
            "eligible_transitions_in_multi_chip_strata": 0,
        })
        self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 0)

    def test_read_pair_does_not_match_distinct_decimal_biases_rounded_alike(self):
        rows = triplet()
        rows[2][6] = "0.200000000000000001"
        result = self.run_rows(rows)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["eligible_transitions"], 0)
        self.assertEqual(report["rejected_transitions_by_primary_reason"], {
            "read_voltage_mismatch": 1,
        })
        self.assertNotIn(rows[2][6], result.stdout)
        # Equivalent decimal spellings still match.
        rows[2][6] = "0.2000E0"
        self.assertEqual(self.run_rows(rows).returncode, 0)

    def test_cross_chip_support_requires_exact_declared_read_bias(self):
        a, b = triplet(), triplet("chipB")
        b[0][6] = b[2][6] = "0.200000000000000001"
        result = self.run_rows(a + b, extra=("--require-shared-action",))
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["eligible_transitions"], 2)
        for key in ("declared_read_condition_coverage", "declared_exact_action_coverage"):
            self.assertEqual(report[key], {
                "declared_strata": 2,
                "multi_chip_strata": 0,
                "eligible_transitions_in_multi_chip_strata": 0,
            })
        b[0][6], b[2][6] = "200e-3", "0.2"
        result = self.run_rows(a + b, extra=("--require-shared-action",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["declared_exact_action_coverage"]["multi_chip_strata"],
            1,
        )

    def test_shared_protocol_does_not_imply_shared_action(self):
        a, b = triplet(), triplet("chipB")
        b[1][7] = "4e-7"
        report = json.loads(self.run_rows(a + b).stdout)
        self.assertEqual(report["declared_read_condition_coverage"]["multi_chip_strata"], 1)
        self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 0)

    def test_exact_declared_action_does_not_merge_distinct_decimal_settings(self):
        for field, distinct, equal in (
            (6, "-1.20000000000000001", "-1.20E0"),
            (7, "2.00000000000000001e-7", "0.000000200"),
        ):
            with self.subTest(field=field):
                a, b = triplet(), triplet("chipB")
                self.assertEqual(float(a[1][field]), float(distinct))
                b[1][field] = distinct
                result = self.run_rows(a + b)
                self.assertEqual(result.returncode, 0)
                report = json.loads(result.stdout)
                self.assertEqual(report["eligible_transitions"], 2)
                self.assertEqual(report["declared_read_condition_coverage"]["multi_chip_strata"], 1)
                self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 0)
                self.assertEqual(report["declared_exact_action_coverage"]["declared_strata"], 2)

                b[1][field] = equal
                result = self.run_rows(a + b)
                self.assertEqual(result.returncode, 0)
                exact = json.loads(result.stdout)["declared_exact_action_coverage"]
                self.assertEqual(exact["multi_chip_strata"], 1)
                self.assertEqual(exact["eligible_transitions_in_multi_chip_strata"], 2)

    def test_opt_in_shared_action_gate_keeps_structural_gate_and_report(self):
        gate = ("--require-shared-action",)
        a, b = triplet(), triplet("chipB")
        b[1][7] = "0.000000200"
        shared = self.run_rows(a + b, extra=gate)
        self.assertEqual(shared.returncode, 0, shared.stderr)
        self.assertEqual(json.loads(shared.stdout)["declared_exact_action_coverage"]["multi_chip_strata"], 1)

        invalid = self.run_rows(a + b + triplet("chipC")[1:], extra=gate)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(json.loads(invalid.stdout)["eligible_transitions"], 2)

        b[1][7] = "4e-7"
        legacy = self.run_rows(a + b)
        blocked = self.run_rows(a + b, extra=gate)
        self.assertEqual(legacy.returncode, 0)
        self.assertEqual(blocked.returncode, 1)
        self.assertEqual(blocked.stdout, legacy.stdout)
        self.assertEqual(json.loads(blocked.stdout)["declared_exact_action_coverage"]["multi_chip_strata"], 0)

    def test_exact_action_coverage_counts_chips_not_repeats(self):
        a, b, c = triplet(), triplet("chipB"), triplet(key="t2", start=3)
        report = json.loads(self.run_rows(a + b + c).stdout)
        self.assertEqual(report["declared_exact_action_coverage"], {
            "declared_strata": 1, "multi_chip_strata": 1,
            "eligible_transitions_in_multi_chip_strata": 3,
        })
        report = json.loads(self.run_rows(a + c).stdout)
        self.assertEqual(report["declared_exact_action_coverage"]["multi_chip_strata"], 0)

    def test_frozen_action_roster_catches_swaps_that_identity_only_accepts(self):
        a, b, c = triplet(), triplet("chipB"), triplet("chipC")
        b[1][7] = "8e-7"
        plan = [planned(a), planned(b), planned(c)]
        flag = ("--diagnose-joint-chip-support",)
        ok = self.run_rows(a+b+c, actions=plan, extra=flag)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout)["expected_action_plan"]
                         ["matching_exact_action_coverage"]["multi_chip_strata"], 1)

        # Same roster and three structurally coherent triplets, but two actions
        # are delivered to the other transition. A real structural pass is not
        # evidence of planned intervention coverage.
        a[1][7], b[1][7] = b[1][7], a[1][7]
        structural = self.run_rows(a+b+c, roster=[row[:4] for row in plan])
        self.assertEqual(structural.returncode, 0)
        audited = self.run_rows(a+b+c, actions=plan, extra=flag)
        self.assertEqual(audited.returncode, 1, audited.stderr)
        report = json.loads(audited.stdout)
        self.assertEqual(report["eligible_transitions"], 3)
        self.assertEqual(report["expected_action_plan"], {
            "matching_structurally_eligible_transitions": 1,
            "mismatching_structurally_eligible_transitions": 2,
            "mismatching_transitions_by_action_field": {"write_width_s": 2},
            "matching_exact_action_coverage": {
                "declared_strata": 1, "multi_chip_strata": 0,
                "eligible_transitions_in_multi_chip_strata": 0,
            },
        })
        self.assertEqual(report["declared_exact_action_joint_chip_support"]
                         ["matching_action_roster_chips"], {
            "declared_chip_denominator": 3,
            "exact_action_strata_by_distinct_chip_count": {"1": 1},
            "exact_action_strata_supported_by_all_declared_chips": 0,
        })
        self.assertNotIn("privateCell", audited.stdout)

        # Matching an action plan is not itself a shared-action result.
        a[1][7], b[1][7], c[1][7] = "2e-7", "8e-7", "6e-7"
        disjoint = [planned(x) for x in (a, b, c)]
        self.assertEqual(self.run_rows(a+b+c, actions=disjoint).returncode, 0)
        self.assertEqual(self.run_rows(a+b+c, actions=disjoint,
                         extra=("--require-shared-action",)).returncode, 1)

    def test_action_plan_decimal_and_status_are_independently_checked(self):
        a, b = triplet(), triplet("chipB")
        c, d = triplet("chipC"), triplet("chipD")
        expected = [planned(x) for x in (a, b, c)]
        expected[0][5:] = ["2.000e-1", "-1.20", "0.000000200"]
        self.assertEqual(self.run_rows(a+b+c, actions=expected).returncode, 0)

        # Distinct exact values sharing binary64 encodings remain distinct.
        a[0][6] = a[-1][6] = "0.200000000000000001"
        a[1][6] = "-1.20000000000000001"
        for x in a:
            x[-1] = "actual_protocol"
        res = self.run_rows(a+b[:2]+d, actions=expected)
        self.assertEqual(res.returncode, 1)
        r = json.loads(res.stdout)
        self.assertEqual(r["expected_roster"], {
            "expected_transitions": 3, "missing_expected_transitions": 1,
            "present_expected_ineligible_transitions": 1, "unexpected_captured_transitions": 1,
        })
        self.assertEqual(r["expected_action_plan"]["matching_structurally_eligible_transitions"], 0)
        self.assertEqual(r["expected_action_plan"]["mismatching_structurally_eligible_transitions"], 1)
        self.assertEqual(r["expected_action_plan"]["mismatching_transitions_by_action_field"],
                         {"protocol": 1, "read_voltage_V": 1, "write_voltage_V": 1})

    def test_malformed_action_plan_and_incompatible_roster_fail_closed(self):
        a = triplet()
        good = planned(a)
        for cases in ([], [good, good], [good[:-1]], [good[:-1]+["0"]],
                      [good[:4]+["bad protocol"]+good[5:]], [good[:-2]+["inf",good[-1]]]):
            got = self.run_rows(a, actions=cases)
            self.assertEqual((got.returncode, got.stdout), (2, ""))
        self.assertEqual(self.run_rows(a, actions=[good], roster=[good[:4]]).returncode, 2)
        self.assertEqual(self.run_rows(a, actions=[good], action_header=ACTION_HEADER[::-1]).returncode, 2)
        self.assertEqual(self.run_rows(a, actions=[good[::-1]], action_header=ACTION_HEADER[::-1]).returncode, 0)

    def test_missing_before_not_inferred(self):
        result = self.run_rows(triplet()[1:])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["rejected_transitions_by_primary_reason"],
                         {"expected_exactly_pre_write_post": 1})

    def test_read_voltage_mismatch_and_nonfinite_write_width(self):
        a, b = triplet(), triplet(key="t2", start=3)
        a[2][6] = "0.3"
        b[1][7] = "1e309"
        result = self.run_rows(a + b)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["rejected_transitions_by_primary_reason"],
                         {"invalid_event_fields": 1, "read_voltage_mismatch": 1})

    def test_protocol_mismatch_is_not_pooled(self):
        rows = triplet()
        rows[2][9] = "different_protocol"
        result = self.run_rows(rows)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["rejected_transitions_by_primary_reason"],
                         {"protocol_mismatch": 1})

    def test_gaps_quarantine_not_reindexed(self):
        a = triplet()
        a[2][4] = 3
        result = self.run_rows(a)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["rejected_transitions_by_primary_reason"],
                         {"noncontiguous_episode_events": 1})

    def test_old_transition_reappears(self):
        a, b = triplet(), triplet(key="t2", start=2)
        a[-1][4] = 5
        result = self.run_rows(a[:2] + b + a[-1:])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["eligible_transitions"], 1)

    def test_duplicate_event_index_is_fatal_and_redacted(self):
        a = triplet()
        a[1][4] = a[0][4]
        result = self.run_rows(a)
        self.assertEqual(result.returncode, 2)
        self.assertIn("indices must increase", result.stderr)
        self.assertNotIn("privateCell", result.stderr)

    def test_header_only_cannot_assert_readiness(self):
        result = self.run_rows([])
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["eligible_transitions"], 0)

    def test_repeated_header_field_is_invalid(self):
        result = self.run_rows([], HEADER[:-1] + ("kind",))
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
