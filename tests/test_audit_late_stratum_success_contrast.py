from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_late_stratum_success_contrast as tool


SCOPE = {
    "cohort_id": "c",
    "strata_assignment_id": "stratum-map",
    "programme_episode_scope_id": "episodes",
    "visit_id": "late",
    "threshold_rule_id": "threshold-1",
    "measurement_semantics_id": "bounded-read",
}


def fixture(na=2, nb=3, a=0, b=1, p=1, q=2, interval=(1, 3)):
    obs = {
        **SCOPE, "observation_source_id": "observations",
        "fixed_disjoint_exhaustive_strata": True,
        "missing_outcomes_are_defined_binary": True,
        "strata": [
            dict(stratum_id="early-pass", enrolled=na, observed_success=a, missing=p),
            dict(stratum_id="early-fail", enrolled=nb, observed_success=b, missing=q),
        ],
    }
    out = {"observed": obs}
    if interval is not None:
        out["aggregate"] = dict(**SCOPE, source_id="independent-audit",
                                independently_certified=True, lower_inclusive=interval[0],
                                upper_inclusive=interval[1])
    return out


class LateContrast(unittest.TestCase):
    def test_interior_opposite_sign_despite_endpoint_plugin(self):
        out = tool.audit(fixture())
        self.assertEqual(out["contrast_bounds"], {"lower_inclusive": "-1", "upper_inclusive": "1/6"})
        self.assertEqual(out["endpoint_witnesses"]["upper"], {"missing_success": [1, 0], "total_success": 2})
        self.assertIsNone(out["direction"])
        self.assertEqual(tool.audit(fixture(interval=(3, 4)))["direction"], "B_GREATER")
        self.assertEqual(tool.audit(fixture(interval=None))["contrast_bounds"], out["contrast_bounds"])

    def test_all_small_counts_vs_literal_binary_completions(self):
        for na, nb in ((1, 1), (1, 2), (2, 3), (3, 2), (3, 4)):
            for a, b in product(range(na+1), range(nb+1)):
                for p, q in product(range(na-a+1), range(nb-b+1)):
                    completions = [(sum(bits[:p]), sum(bits[p:]))
                                   for bits in product((0, 1), repeat=p+q)]
                    for low in range(na+nb+1):
                        for high in range(low, na+nb+1):
                            feasible = {(x, y) for x, y in completions if low <= a+b+x+y <= high}
                            data = fixture(na, nb, a, b, p, q, (low, high))
                            if not feasible:
                                with self.assertRaisesRegex(ValueError, "counts conflict"):
                                    tool.audit(data)
                                continue
                            out = tool.audit(data)
                            def delta(x, y):
                                return Fraction(a+x, na)-Fraction(b+y, nb)
                            verdict = [delta(x, y) for x, y in feasible]
                            mn, mx = min(verdict), max(verdict)
                            self.assertEqual(
                                [Fraction(out["contrast_bounds"][k])
                                 for k in ("lower_inclusive", "upper_inclusive")],
                                [mn, mx],
                            )
                            self.assertEqual(out["direction"],
                                             "A_GREATER" if mn > 0 else "B_GREATER" if mx < 0 else None)
                            for label, bound in (("lower", mn), ("upper", mx)):
                                wit = out["endpoint_witnesses"][label]
                                x, y = wit["missing_success"]
                                self.assertIn((x, y), feasible)
                                self.assertEqual(delta(x, y), bound)
                                self.assertEqual(wit["total_success"], a+b+x+y)

    def test_signed_differential_requires_qualification_and_keeps_individual_bounds(self):
        data = fixture(2, 3, 0, 0, 2, 3, None)
        pair = data["paired_counters"] = dict(
            **SCOPE, source_id="paired-counters", independently_certified=True,
            subtotal_stratum_id="early-pass",
            a_subtotal=dict(reported=0, error_lower=-1, error_upper=1),
            combined_total=dict(reported=2, error_lower=-2, error_upper=2),
        )
        self.assertIsNone(tool.audit(data)["direction"])
        pair["differential_error"] = dict(
            qualification_id="qualified-subset", error_lower=-1, error_upper=1)
        self.assertEqual(tool.audit(data)["contrast_bounds"],
                         {"lower_inclusive": "-1", "upper_inclusive": "1/6"})
        pair["differential_error"]["error_upper"] = 0
        out = tool.audit(data)
        self.assertEqual(out["direction"], "B_GREATER")
        self.assertEqual(out["contrast_bounds"],
                         {"lower_inclusive": "-1", "upper_inclusive": "-1/6"})
        self.assertEqual(out["feasible_stratum_success"], [[0, 1], [2, 3]])
        self.assertEqual(out["endpoint_witnesses"]["upper"],
                         {"missing_success": [1, 2], "total_success": 3})
        pair["combined_total"].update(error_lower=2, error_upper=2)
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            tool.audit(data)
        pair["differential_error"]["qualification_id"] = "paired-counters"
        with self.assertRaisesRegex(ValueError, "distinct qualification"):
            tool.audit(data)


    def test_complementary_subtotal_combines_without_overwriting_other_evidence(self):
        data = fixture(2, 2, 0, 0, 2, 2, None)
        pair = data["paired_counters"] = dict(
            **SCOPE, source_id="paired-counters", independently_certified=True,
            subtotal_stratum_id="early-pass",
            a_subtotal=dict(reported=0, error_lower=-1, error_upper=1),
            combined_total=dict(reported=0, error_lower=-1, error_upper=1),
        )
        baseline = tool.audit(data)
        self.assertIsNone(baseline["direction"])
        self.assertNotIn("complementary_subtotal_source_id", baseline)
        extra = data["complementary_subtotal"] = dict(
            **SCOPE, source_id="second-inventory", independently_certified=True,
            subtotal_stratum_id="early-fail",
            b_subtotal=dict(reported=2, error_lower=-1, error_upper=1),
        )
        out = tool.audit(data)
        self.assertEqual(out["complementary_subtotal_source_id"], "second-inventory")
        self.assertEqual(out["feasible_stratum_success"], [[0, 0], [1, 1]])
        self.assertEqual(out["contrast_bounds"],
                         {"lower_inclusive": "-1/2", "upper_inclusive": "-1/2"})
        self.assertEqual(out["direction"], "B_GREATER")
        for name, value in (("visit_id", "elsewhere"), ("subtotal_stratum_id", "early-pass"),
                            ("source_id", "paired-counters"), ("independently_certified", 1)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                tool.audit(dict(data, complementary_subtotal=dict(extra, **{name: value})))
        pair["differential_error"] = dict(
            qualification_id="topology-check", error_lower=0, error_upper=0)
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            tool.audit(data)
        with self.assertRaisesRegex(ValueError, "separate certified evidence"):
            tool.audit(dict(data, complementary_subtotal=dict(extra, source_id="topology-check")))
        del data["paired_counters"]
        with self.assertRaisesRegex(ValueError, "only with paired counters"):
            tool.audit(data)

    def test_sensitivity_distinguishes_individual_bounds_from_source_removal(self):
        data = fixture(2, 3, 0, 0, 2, 3, None)
        data["paired_counters"] = dict(
            **SCOPE, source_id="by-roster-counting", independently_certified=True,
            subtotal_stratum_id="early-pass",
            a_subtotal=dict(reported=0, error_lower=-1, error_upper=1),
            combined_total=dict(reported=1, error_lower=-1, error_upper=1),
        )
        data["complementary_subtotal"] = dict(
            **SCOPE, source_id="other-counting", independently_certified=True,
            subtotal_stratum_id="early-fail",
            b_subtotal=dict(reported=3, error_lower=-1, error_upper=1),
        )
        legacy = tool.audit(data)
        self.assertEqual(tool.audit(dict(data, report_evidence_sensitivity=False)), legacy)
        out = tool.audit(dict(data, report_evidence_sensitivity=True))
        self.assertEqual(out["direction"], "B_GREATER")
        arms = out.pop("evidence_sensitivity")
        self.assertEqual(out, legacy)
        self.assertTrue(arms["a_subtotal"]["same_direction"])
        self.assertTrue(arms["a_subtotal"]["same_contrast_bounds"])
        self.assertTrue(arms["combined_total"]["same_direction"])
        self.assertFalse(arms["combined_total"]["same_contrast_bounds"])
        self.assertFalse(arms["paired_source"]["same_direction"])
        self.assertEqual(arms["paired_source"]["contrast_bounds"],
                         {"lower_inclusive": "-1", "upper_inclusive": "1/3"})
        self.assertEqual(arms["paired_source"]["endpoint_witnesses"]["upper"],
                         {"missing_success": [2, 2], "total_success": 4})
        data["paired_counters"]["differential_error"] = dict(
            qualification_id="checked", error_lower=-1, error_upper=-1)
        extra_arms = tool.audit(dict(data, report_evidence_sensitivity=True))["evidence_sensitivity"]
        self.assertEqual(extra_arms["paired_source"], arms["paired_source"])
        self.assertIn("differential_error", extra_arms)
        with self.assertRaisesRegex(ValueError, "boolean"):
            tool.audit(dict(data, report_evidence_sensitivity=1))
        with self.assertRaisesRegex(ValueError, "used with paired"):
            tool.audit(dict(fixture(), report_evidence_sensitivity=True))

    def test_inclusion_minimal_evidence_keeps_alternatives_with_unequal_sizes(self):
        data = fixture(2, 3, 0, 0, 1, 2, None)
        pair = data["paired_counters"] = dict(
            **SCOPE, source_id="paired-counting", independently_certified=True,
            subtotal_stratum_id="early-pass",
            a_subtotal=dict(reported=0, error_lower=-1, error_upper=1),
            combined_total=dict(reported=3, error_lower=-1, error_upper=1),
            differential_error=dict(qualification_id="relational-check",
                                    error_lower=-1, error_upper=1),
        )
        data["complementary_subtotal"] = dict(
            **SCOPE, source_id="other-counting", independently_certified=True,
            subtotal_stratum_id="early-fail",
            b_subtotal=dict(reported=3, error_lower=-1, error_upper=1),
        )
        baseline = tool.audit(data)
        self.assertEqual(tool.audit(dict(data, report_minimal_evidence=False)), baseline)
        out = tool.audit(dict(data, report_minimal_evidence=True))
        minimal = out.pop("minimal_direction_evidence")
        self.assertEqual(out, baseline)
        self.assertEqual([arm["groups"] for arm in minimal],
                         [["complementary_source"], ["paired_source", "differential_qualification"]])
        for arm in minimal:
            self.assertEqual(arm["direction"], "B_GREATER")
            self.assertEqual(arm["contrast_bounds"],
                             {"lower_inclusive": "-2/3", "upper_inclusive": "-1/6"})
            self.assertEqual(arm["endpoint_witnesses"]["upper"],
                             {"missing_success": [1, 2], "total_success": 3})

        del data["complementary_subtotal"]
        del pair["differential_error"]
        self.assertEqual(tool.audit(dict(data, report_minimal_evidence=True))[
            "minimal_direction_evidence"], [])
        data["observed"]["strata"][1].update(observed_success=2, missing=0)
        out = tool.audit(dict(data, report_minimal_evidence=True, report_evidence_sensitivity=True))
        self.assertEqual(out["minimal_direction_evidence"][0]["groups"], [])
        self.assertEqual(len(out["minimal_direction_evidence"]), 1)
        self.assertIn("evidence_sensitivity", out)
        with self.assertRaisesRegex(ValueError, "boolean"):
            tool.audit(dict(data, report_minimal_evidence=1))
        with self.assertRaisesRegex(ValueError, "used with paired"):
            tool.audit(dict(fixture(), report_minimal_evidence=True))

    def test_predeclared_fault_budget_unions_every_branch_and_keeps_baseline(self):
        data = fixture(2, 3, 0, 0, 2, 3, None)
        pair = data["paired_counters"] = dict(
            **SCOPE, source_id="paired-counting", independently_certified=True,
            subtotal_stratum_id="early-pass",
            a_subtotal=dict(reported=0, error_lower=-1, error_upper=1),
            combined_total=dict(reported=1, error_lower=-1, error_upper=1),
            differential_error=dict(qualification_id="relational-check",
                                    error_lower=-1, error_upper=-1),
        )
        data["complementary_subtotal"] = dict(
            **SCOPE, source_id="other-counting", independently_certified=True,
            subtotal_stratum_id="early-fail",
            b_subtotal=dict(reported=3, error_lower=-1, error_upper=1),
        )
        baseline = tool.audit(data)
        model = data["source_fault_model"] = dict(
            **SCOPE, qualification_id="fault-assessment", max_failed_groups=1,
            may_fail=["complementary_source", "paired_source"])
        out = tool.audit(data)
        fault = out.pop("source_fault_sensitivity")
        self.assertEqual(out, baseline)
        self.assertEqual(out["direction"], "B_GREATER")
        self.assertIsNone(fault["direction"])
        self.assertEqual(fault["contrast_bounds"], {"lower_inclusive": "-1", "upper_inclusive": "1/3"})
        self.assertEqual([b["omitted_group"] for b in fault["branches"]],
                         [None, "paired_source", "complementary_source"])
        self.assertEqual(fault["endpoint_witnesses"]["upper"],
                         {"omitted_group": "paired_source", "missing_success": [2, 2], "total_success": 4})
        model["may_fail"] = ["complementary_source", "differential_qualification"]
        self.assertEqual(tool.audit(data)["source_fault_sensitivity"]["direction"], "B_GREATER")
        for name, value in (("may_fail", []), ("may_fail", ["x"]), ("max_failed_groups", True),
                            ("qualification_id", "other-counting"), ("visit_id", "other-visit")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                tool.audit(dict(data, source_fault_model=dict(model, **{name: value})))
        pair["combined_total"]["error_lower"] = pair["combined_total"]["error_upper"] = 1
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            tool.audit(data)

    def test_bad_scope_independence_counts_and_order(self):
        for name in SCOPE:
            data = fixture()
            data["aggregate"][name] = "other"
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "aggregate scope"):
                tool.audit(data)
        for mutation in (
                {"source_id": "observations"}, {"independently_certified": 1},
                {"lower_inclusive": 4}, {"upper_inclusive": 6}, {"lower_inclusive": True}):
            data = fixture()
            data["aggregate"].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                tool.audit(data)
        for mutation in (
                {"enrolled": 0}, {"enrolled": True}, {"observed_success": 3},
                {"missing": 3}, {"stratum_id": "early-fail"}):
            data = fixture()
            data["observed"]["strata"][0].update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                tool.audit(data)
        for key in ("fixed_disjoint_exhaustive_strata", "missing_outcomes_are_defined_binary"):
            data = fixture()
            data["observed"][key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                tool.audit(data)
        data = fixture()
        data["aggregate"] = None
        with self.assertRaises(ValueError):
            tool.audit(data)

    def test_large_integer_scale_and_tie(self):
        big = 2**400+1
        out = tool.audit(fixture(2*big, 3*big, 0, big, big, 2*big, (big, 3*big)))
        self.assertEqual(out["contrast_bounds"], {"lower_inclusive": "-1", "upper_inclusive": "1/6"})
        tie = tool.audit(fixture(2, 3, 0, 0, 0, 0, None))
        self.assertIsNone(tie["direction"])
        self.assertEqual(tie["contrast_bounds"], {"lower_inclusive": "0", "upper_inclusive": "0"})

    def test_cli_reads_checked_receipts_and_rejects_duplicate_fields(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "input.json"
            cmd = [sys.executable, tool.__file__, str(p)]
            data = fixture()
            p.write_text(json.dumps(data), encoding="utf-8")
            good = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(good.stdout), tool.audit(data))
            p.write_text(json.dumps(data)[:-1] + ', "observed": {}}', encoding="utf-8")
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertIn("duplicate JSON field", bad.stderr)


if __name__ == "__main__":
    unittest.main()
