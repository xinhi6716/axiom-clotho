"""Invented evidence only; saved evaluation checks never fit models."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pandas as pd
from groupbench import benchmark, validate_evaluation_bundle
from groupbench.cli import main
from groupbench.verification import verify_bundle


class EvaluationSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = pd.DataFrame({'g': ['001', 'NA', 'nan', 'Inf', 'x', 'y'] * 2,
                              'x': range(12), 'y': [i*i/10 for i in range(12)]})
        cls.results = [benchmark(frame, target='y', group='g', baselines=('dummy',),
                                 outer_splits=3, inner_splits=2, categorical_encoding=encoding,
                                 objective='mae') for encoding in ('legacy-v1', 'distinct-v2')]
        frame['y'] = 3.0
        cls.constant = benchmark(frame, target='y', group='g', baselines=('dummy',), outer_splits=3, inner_splits=2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.results[0].write(self.root)

    def rehash(self):
        path = self.root / 'checksums.json'
        checks = json.loads(path.read_text())
        checks['files'] = {name: hashlib.sha256((self.root/name).read_bytes()).hexdigest() for name in checks['files']}
        path.write_text(json.dumps(checks))

    def mutate_json(self, name, action):
        path = self.root / name
        data = json.loads(path.read_text()); action(data)
        path.write_text(json.dumps(data)); self.rehash()

    def test_writer_versions_literal_groups_and_no_fit_or_write(self):
        for result in [*self.results, self.constant]:
            with tempfile.TemporaryDirectory() as temp:
                result.write(temp)
                before = {p.name: p.read_bytes() for p in Path(temp).iterdir()}
                with patch('groupbench.model.GroupBenchRegressor._fit_prepared', side_effect=AssertionError('fit forbidden')):
                    checked = validate_evaluation_bundle(temp)
                self.assertEqual((checked.n_rows, checked.n_groups, checked.n_models), (12, 6, 2))
                self.assertEqual(before, {p.name: p.read_bytes() for p in Path(temp).iterdir()})

    def test_extended_nonselected_family_refit_must_match_saved_scores(self):
        # Constant target forces stable ties. Ridge is not selected because
        # its family follows Dummy in the frozen candidate order.
        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12), "y": 3.0})
        fit = benchmark(frame, target="y", group="g",
                        baselines=("dummy", "ridge", "group_median"),
                        outer_splits=3, inner_splits=2)
        fit.write(self.root, overwrite=True)
        original = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual(original["schema_version"], "1.2")
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        audit = original["outer_folds"][0]
        self.assertEqual(audit["selected_family"], "dummy")
        ridge = [r for r in audit["inner_selection"] if r["family"] == "ridge"]
        self.assertGreater(len(ridge), 1)
        self.assertTrue(all(r["selection_score"] == ridge[0]["selection_score"] for r in ridge))
        self.assertEqual(audit["family_candidates"]["ridge"], ridge[0]["candidate"])

        self.mutate_json("manifest.json", lambda m: m["outer_folds"][0]["family_candidates"].update(
            ridge=ridge[1]["candidate"]))
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "extended evaluation family winners"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].pop("family_candidates"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

    def test_rehashed_evaluation_package_source_map_must_match_declared_aggregate(self):
        from groupbench.package_source import _source_map_digest

        written = json.loads((self.root / "manifest.json").read_text())["package_source"]
        if written.get("status") != "available":
            self.skipTest("genuine writer could not observe its package source")
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

        def modify_map(manifest):
            declaration = manifest["package_source"]
            path = next(iter(declaration["files"]))
            previous = declaration["files"][path]
            declaration["files"][path] = ("0" if previous[0] != "0" else "1") + previous[1:]

        self.mutate_json("manifest.json", modify_map)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "package source-map aggregate digest"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        def reconcile_declaration(manifest):
            source = manifest["package_source"]
            source["sha256"] = _source_map_digest(source["files"])

        self.mutate_json("manifest.json", reconcile_declaration)
        with patch("groupbench.package_source.observe_package_source", side_effect=AssertionError):
            self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        self.mutate_json("manifest.json", lambda m: m["package_source"].update(scope="historic-opaque"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        self.mutate_json("manifest.json", lambda m: m.pop("package_source"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

    def test_standard_run_key_opt_in_preserves_legacy_default(self):
        from groupbench.evaluation import _evaluation_run_key

        self.assertEqual(validate_evaluation_bundle(self.root, require_run_key=True).n_rows, 12)
        self.mutate_json("manifest.json", lambda m: m.update(
            run_key=("0" if m["run_key"][0] != "0" else "1") + m["run_key"][1:]))
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        with self.assertRaisesRegex(ValueError, "evaluation run-key declaration"):
            validate_evaluation_bundle(self.root, require_run_key=True)
        with patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(main(["validate-evaluation-bundle", str(self.root), "--require-run-key"]), 2)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        def consistent_but_unverified(manifest):
            manifest["data_sha256"] = "0" * 64
            manifest["run_key"] = _evaluation_run_key(manifest["data_sha256"], manifest["config"])

        self.mutate_json("manifest.json", consistent_but_unverified)
        self.assertEqual(validate_evaluation_bundle(self.root, require_run_key=True).n_rows, 12)
        self.mutate_json("manifest.json", lambda m: m.pop("data_sha256"))
        self.mutate_json("manifest.json", lambda m: m.pop("run_key"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        with self.assertRaisesRegex(ValueError, "evaluation run-key declaration"):
            validate_evaluation_bundle(self.root, require_run_key=True)

    def test_writer_duplicate_counts_require_within_group_target_partners(self):
        cases = (
            ("capacity", [0] * 6 + [1] * 6, 12, 10),
            ("singleton", [0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 1], 7, 6),
        )
        for reason, targets, expected, changed_across in cases:
            with self.subTest(reason=reason):
                frame = pd.DataFrame({"g": list("abcdef") * 2, "x": targets, "y": targets})
                result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                                   outer_splits=3, inner_splits=2)
                result.write(self.root, overwrite=True)
                saved = json.loads((self.root / "manifest.json").read_text())["data_diagnostics"]
                self.assertEqual(saved["identical_feature_target_rows"], expected)
                self.assertEqual(saved["identical_feature_target_rows_across_groups"], expected)
                self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
                self.mutate_json("manifest.json", lambda m: m["data_diagnostics"].update(
                    identical_feature_target_rows_across_groups=changed_across))
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "within-group-only duplicate"):
                    validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
                self.mutate_json("manifest.json", lambda m: m.pop("data_diagnostics"))
                self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

    def test_cross_pattern_budget_limits_duplicate_singleton_rows(self):
        # Each target 0, 1, 2 has a repeated (A, target) cell and one B
        # singleton. Only target 0 joins an across-group pattern here.
        frame = pd.DataFrame({
            "g": ["A", "A", "B"] * 3 + ["C", "D", "E"],
            "x": [0, 0, 0, 1, 1, 11, 2, 2, 12, 3, 4, 5],
            "y": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 5],
        })
        fit = benchmark(frame, target="y", group="g", baselines=("dummy",),
                        outer_splits=3, inner_splits=2)
        fit.write(self.root, overwrite=True)
        fields = ("identical_feature_target_rows", "identical_feature_target_rows_across_groups",
                  "cross_group_duplicate_patterns")
        report = json.loads((self.root / "manifest.json").read_text())["data_diagnostics"]
        self.assertEqual(tuple(report[key] for key in fields), (7, 3, 1))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

        # Nine duplicate rows would require all three singleton targets
        # to take part in cross-group patterns, yet only one is declared.
        self.mutate_json("manifest.json", lambda m: m["data_diagnostics"].update(
            identical_feature_target_rows=9))
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "singleton duplicates.*cross-group pattern budget"):
            validate_evaluation_bundle(self.root)
        reply = subprocess.run(
            [sys.executable, "-m", "groupbench", "validate-evaluation-bundle", str(self.root)],
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
            text=True, capture_output=True, timeout=30, check=False,
        )
        self.assertEqual((reply.returncode, reply.stdout), (2, ""))
        self.assertIn("cross-group pattern budget", reply.stderr)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Historical narrow receipts without these diagnostics still work.
        self.mutate_json("manifest.json", lambda m: m.pop("data_diagnostics"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

    def test_duplicate_row_parity_uses_the_correct_retained_cell(self):
        # Labels confined to two rows worldwide force the total count to be even.
        # For the within-only check, targets can have triples globally, but
        # if no individual group/target cell has three then every within-only
        # pattern still consumes exactly a pair.
        fixtures = (
            (list("aabbccdd"), [0, 0, 1, 1, 2, 2, 3, 3],
             (3, 0, 0), "duplicate diagnostics are impossible"),
            (list("aabbccdd"), [0, 0, 0, 0, 0, 1, 2, 2],
             (6, 3, 1), "within-group-only duplicate"),
        )
        for groups, targets, (total, across, patterns), error in fixtures:
            with self.subTest(error=error):
                frame = pd.DataFrame({"g": groups, "x": targets, "y": targets})
                benchmark(frame, target="y", group="g", baselines=("dummy",),
                          outer_splits=2, inner_splits=2).write(self.root, overwrite=True)
                self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
                self.mutate_json("manifest.json", lambda m: m["data_diagnostics"].update(
                    identical_feature_target_rows=total,
                    identical_feature_target_rows_across_groups=across,
                    cross_group_duplicate_patterns=patterns))
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                with self.assertRaisesRegex(ValueError, error):
                    validate_evaluation_bundle(self.root)

        # A real triple in one target/group cell permits odd totals and odd
        # within-only counts; the validator must not impose blanket parity.
        frame = pd.DataFrame({"g": list("aaabbccdd"), "x": list(range(9)),
                              "y": [0, 0, 0, 1, 2, 3, 4, 5, 6]})
        frame.loc[:2, "x"] = 0
        benchmark(frame, target="y", group="g", baselines=("dummy",),
                  outer_splits=2, inner_splits=2).write(self.root, overwrite=True)
        audit = json.loads((self.root / "manifest.json").read_text())["data_diagnostics"]
        self.assertEqual(audit["identical_feature_target_rows"], 3)
        self.assertEqual(audit["identical_feature_target_rows_across_groups"], 0)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 9)

    def test_cross_group_duplicate_rows_cannot_spread_one_pattern_across_targets(self):
        # Three same-target pairs from different groups. No target has
        # enough rows to explain three duplicated rows in one pattern.
        frame = pd.DataFrame({"g": ["a", "b", "a", "b", "c", "d"],
                              "x": [1, 1, 2, 2, 3, 3], "y": [1, 1, 2, 2, 3, 3]})
        benchmark(frame, target="y", group="g", baselines=("dummy",),
                  outer_splits=2, inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 6)

        def claim_impossible_pattern(manifest):
            manifest["data_diagnostics"].update(
                identical_feature_target_rows=4, identical_feature_target_rows_across_groups=3,
                cross_group_duplicate_patterns=1)

        self.mutate_json("manifest.json", claim_impossible_pattern)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "duplicate diagnostics are impossible"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        self.mutate_json("manifest.json", lambda m: m.pop("data_diagnostics"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 6)

    def test_retained_declared_raw_source_digest_matches_writer_type_contract(self):
        frame = pd.DataFrame({"g": list("abcd") * 2, "x": range(8), "y": range(8)})
        source = "aF" * 32
        benchmark(frame, target="y", group="g", baselines=("dummy",), source_sha256=source,
                  outer_splits=2, inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(json.loads((self.root / "manifest.json").read_text())["source_file_sha256"], source)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        for wrong in (True, 12, "g" * 64, "0" * 63, " " + source, {"path": "raw.csv"}):
            with self.subTest(wrong=wrong):
                self.mutate_json("manifest.json", lambda m: m.update(source_file_sha256=wrong))
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "declared source_file_sha256"):
                    validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        # Replay corroborates the declaration's type, not its source value.
        self.mutate_json("manifest.json", lambda m: m.update(source_file_sha256="C" * 64))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        self.mutate_json("manifest.json", lambda m: m.update(source_file_sha256=None))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        self.mutate_json("manifest.json", lambda m: m.pop("source_file_sha256"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

    def test_independent_checksums_digest_disambiguates_valid_evaluation_runs(self):
        name = "checksums.json"
        first = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
        self.assertEqual(validate_evaluation_bundle(self.root, expected_checksums_sha256=first.upper()).n_rows, 12)
        self.results[1].write(self.root, overwrite=True)
        second = hashlib.sha256((self.root / name).read_bytes()).hexdigest()
        self.assertNotEqual(first, second)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)
        with self.assertRaisesRegex(ValueError, "independently recorded digest"):
            validate_evaluation_bundle(self.root, expected_checksums_sha256=first)
        self.assertEqual(validate_evaluation_bundle(self.root, expected_checksums_sha256=second).n_rows, 12)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        for malformed in (True, "z" * 64, "", " " + second):
            with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, "expected_checksums_sha256"):
                validate_evaluation_bundle(self.root, expected_checksums_sha256=malformed)

    def test_extended_v2_replays_inner_dummy_mean_scores(self):
        frame = pd.DataFrame({"g": ["c", "b", "a", "c", "d", "e", "b", "f", "f"],
                              "x": range(9), "y": [20, 3, 2, 5, 4, 8, 7, 9, 6]})
        for objective in ("mae", "group_mae"):
            with self.subTest(objective=objective):
                result = benchmark(frame, target="y", group="g",
                                   baselines=("dummy", "group_balanced_ridge"),
                                   outer_splits=3, inner_splits=2, objective=objective)
                result.write(self.root, overwrite=True)
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

                def rescale(manifest):
                    outer = manifest["outer_folds"][0]
                    record = next(r for r in outer["inner_selection"] if r["family"] == "dummy")
                    self.assertGreater(record["selection_score"], 0)
                    factor = 0.5 if outer["selected_family"] == "dummy" else 2
                    record["selection_score"] *= factor
                    record["inner_fold_scores"] = [x * factor for x in record["inner_fold_scores"]]

                self.mutate_json("manifest.json", rescale)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                           side_effect=AssertionError("fit forbidden")):
                    with self.assertRaisesRegex(ValueError, "inner Dummy mean fold score"):
                        validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
                self.mutate_json("manifest.json", lambda m: m["environment"].update(scikit_learn="historical"))
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

    def test_complete_legacy_ledgers_replay_inner_dummy_scores_without_fitting(self):
        frame = pd.DataFrame({"g": ["c", "b", "a", "c", "d", "e", "b", "f", "f"],
                              "x": range(9), "y": [20, 3, 2, 5, 4, 8, 7, 9, 6]})
        for version, families, encoding in (
                ("1.0", ("dummy", "ridge"), "legacy-v1"),
                ("1.1", ("dummy", "ridge"), "distinct-v2"),
                ("1.2", ("dummy", "ridge", "group_median"), "legacy-v1")):
            for objective in ("mae", "group_mae"):
                with self.subTest(version=version, objective=objective):
                    result = benchmark(frame, target="y", group="g", baselines=families,
                                       categorical_encoding=encoding, outer_splits=3,
                                       inner_splits=2, objective=objective)
                    result.write(self.root, overwrite=True)
                    self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)

                    def rescale(manifest):
                        outer = manifest["outer_folds"][0]
                        record = next(r for r in outer["inner_selection"] if r["family"] == "dummy")
                        self.assertGreater(record["selection_score"], 0)
                        factor = 0.5 if outer["selected_family"] == "dummy" else 2
                        record["selection_score"] *= factor
                        record["inner_fold_scores"] = [x * factor for x in record["inner_fold_scores"]]

                    self.mutate_json("manifest.json", rescale)
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                    with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                               side_effect=AssertionError("fit forbidden")):
                        with self.assertRaisesRegex(ValueError, "inner Dummy mean fold score"):
                            validate_evaluation_bundle(self.root)
                    self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
                    self.mutate_json("manifest.json", lambda m: m["environment"].update(
                        scikit_learn="historical"))
                    self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)

    def test_complete_extended_v1_and_domain_replay_inner_group_median(self):
        frame = pd.DataFrame({"g": list("abcdef") * 2 + ["a"],
                              "d": list("uvwuvw") * 2 + ["u"], "x": range(13),
                              "y": [1, 3, 2, 5, 4, 8, 7, 9, 6, 13, 21, 11, 15]})
        for version, strategy in (("1.2", {"inner_splits": 2}), ("1.3", {
                "inner_strategy": "leave_one_domain_out", "domain": "d", "inner_splits": None})):
            for objective in ("mae", "group_mae"):
                result = benchmark(frame, target="y", group="g", features=("x",),
                                   baselines=("group_median",), outer_splits=2,
                                   objective=objective, **strategy)
                for field in ("constant", "score"):
                    with self.subTest(version=version, objective=objective, field=field):
                        result.write(self.root, overwrite=True)
                        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)

                        def forge(manifest):
                            record = manifest["outer_folds"][0]["inner_selection"][0]
                            if field == "constant":
                                record["inner_fit_details"][0]["details"]["constant"] += 0.25
                            else:
                                self.assertGreater(record["selection_score"], 0)
                                record["selection_score"] *= 2
                                record["inner_fold_scores"] = [2 * s for s in record["inner_fold_scores"]]

                        self.mutate_json("manifest.json", forge)
                        # The byte verifier and internally matching fold/pooled
                        # claims cannot establish the true label-only statistic.
                        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                        with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                                   side_effect=AssertionError("fit forbidden")):
                            error = "constant" if field == "constant" else "fold score"
                            with self.assertRaisesRegex(ValueError, "inner group-median " + error):
                                validate_evaluation_bundle(self.root)
                        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_extended_v2_replays_inner_group_median_constants(self):
        frame = pd.DataFrame({"g": ["a", "b", "b", "c", "d", "d", "e", "f", "f"],
                              "x": range(9), "y": [1, 3, 2, 5, 4, 8, 7, 9, 6]})
        benchmark(frame, target="y", group="g", baselines=("group_median", "group_balanced_ridge"),
                  outer_splits=3, inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

        def replace_inner_constant(manifest):
            outer = manifest["outer_folds"][0]
            record = next(r for r in outer["inner_selection"] if r["family"] == "group_median")
            first = record["inner_fit_details"][0]["details"]
            first["constant"] += 0.5

        self.mutate_json("manifest.json", replace_inner_constant)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "inner group-median constant"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_extended_v2_replays_inner_group_median_loss(self):
        frame = pd.DataFrame({"g": ["a", "b", "b", "c", "d", "d", "e", "f", "f"],
                              "x": range(9), "y": [1, 3, 2, 5, 4, 8, 7, 9, 6]})
        for objective in ("mae", "group_mae"):
            with self.subTest(objective=objective):
                benchmark(frame, target="y", group="g",
                          baselines=("group_median", "group_balanced_ridge"),
                          outer_splits=3, inner_splits=2, objective=objective).write(
                              self.root, overwrite=True)
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

                def rescale(manifest):
                    outer = manifest["outer_folds"][0]
                    record = next(r for r in outer["inner_selection"] if r["family"] == "group_median")
                    self.assertGreater(record["selection_score"], 0)
                    factor = 0.5 if outer["selected_family"] == "group_median" else 2
                    record["selection_score"] *= factor
                    record["inner_fold_scores"] = [x * factor for x in record["inner_fold_scores"]]

                self.mutate_json("manifest.json", rescale)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                           side_effect=AssertionError("fit forbidden")):
                    with self.assertRaisesRegex(ValueError, "inner group-median fold score"):
                        validate_evaluation_bundle(self.root)

    def test_extended_v2_replays_small_group_median_pooled_loss(self):
        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * i * 1e-50 for i in range(12)]})
        benchmark(frame, target="y", group="g",
                  baselines=("group_median", "group_balanced_ridge"),
                  outer_splits=3, inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

        def rescale_pooled_only(manifest):
            outer = manifest["outer_folds"][0]
            record = next(r for r in outer["inner_selection"] if r["family"] == "group_median")
            self.assertGreater(record["selection_score"], 0)
            self.assertLess(record["selection_score"], 1e-12)
            factor = 0.5 if outer["selected_family"] == "group_median" else 2
            record["selection_score"] *= factor

        self.mutate_json("manifest.json", rescale_pooled_only)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        with self.assertRaisesRegex(ValueError, "inner group-median pooled score"):
            validate_evaluation_bundle(self.root)

    def test_declared_legacy_config_candidate_grid_must_match_frozen_recipe(self):
        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * i for i in range(12)]})
        for version, families, encoding in (
                ("1.0", ("dummy", "ridge"), "legacy-v1"),
                ("1.1", ("dummy", "ridge"), "distinct-v2"),
                ("1.2", ("dummy", "ridge", "group_median"), "legacy-v1")):
            with self.subTest(version=version):
                run = benchmark(frame, target="y", group="g", baselines=families,
                                outer_splits=3, inner_splits=2, categorical_encoding=encoding)
                run.write(self.root, overwrite=True)
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)
                self.mutate_json("manifest.json", lambda m: m["config"].pop("candidates"))
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)
                for mutation, edit in (
                        ("order", lambda grid: list(reversed(grid))),
                        ("boolean", lambda grid: grid[:1] + [dict(grid[1], params={"alpha": True})] + grid[2:])):
                    with self.subTest(mutation=mutation):
                        run.write(self.root, overwrite=True)
                        self.mutate_json("manifest.json", lambda m: m["config"].update(
                            candidates=edit(m["config"]["candidates"])))
                        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                        with self.assertRaisesRegex(ValueError, "configured candidate grid"):
                            validate_evaluation_bundle(self.root)
                        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_extended_v1_saved_winner_must_match_complete_selection_ledger(self):
        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * i for i in range(12)]})
        benchmark(frame, target="y", group="g", baselines=("dummy", "group_median"),
                  outer_splits=3, inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.2")

        def make_declared_winner_lose(manifest):
            audit = manifest["outer_folds"][0]
            scores = audit["inner_selection"]
            declared = next(record for record in scores if record["candidate"] == audit["selected_candidate"])
            large = max(item["selection_score"] for item in scores) + 100
            declared.update(selection_score=large, inner_fold_scores=[large] * len(audit["inner_folds"]))

        self.mutate_json("manifest.json", make_declared_winner_lose)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "selected extended candidate differs from saved scores"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        # A historical narrow audit omitting the selected candidate should
        # not be interpreted as an attempt to identify a particular recipe.
        self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].pop("selected_candidate"))
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.2")

    def test_rehashed_false_metrics_fail_but_byte_contract_unchanged(self):
        self.mutate_json('summary.json', lambda d: d['models']['selected']['overall'].update(mae=123456.))
        self.assertEqual(verify_bundle(self.root).bundle_type, 'evaluation')
        with self.assertRaises(ValueError): validate_evaluation_bundle(self.root)

    def test_cli_rebuilds_outer_fold_membership_from_declared_seed(self):
        from groupbench.evaluation import _evaluation_run_key
        from groupbench.splitting import GroupKFold

        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        rows = self.results[0].predictions
        groups = list(rows["group"])
        folds = list(rows["outer_fold"])
        alternate_seed = next(seed for seed in range(1, 20) if any(
            any(folds[i] != fold for i in test)
            for fold, (_, test) in enumerate(GroupKFold(3, seed).split(groups=groups))))

        def change_seed(manifest):
            manifest["config"]["random_state"] = alternate_seed
            for fold, audit in enumerate(manifest["outer_folds"]):
                audit["inner_seed"] = alternate_seed + fold + 1
            # Maintain the run-key declaration; only the source allocation
            # contradicts this seed, not the internal metrics or digests.
            manifest["run_key"] = _evaluation_run_key(manifest["data_sha256"], manifest["config"])

        self.mutate_json("manifest.json", change_seed)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("seeded outer fold assignment", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Readers still accept structurally consistent historical receipts
        # without asserting this runtime can reproduce another NumPy RNG.
        self.mutate_json("manifest.json", lambda m: m["environment"].update(numpy="0.0"))
        self.assertEqual(replay().returncode, 0)

    def test_declared_seed_schedule_is_checked_without_rng_replay(self):
        for version, encoding in (("1.0", "legacy-v1"), ("1.1", "distinct-v2")):
            frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12), "y": range(12)})
            result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                               random_state=0, outer_splits=3, inner_splits=2,
                               categorical_encoding=encoding)
            self.assertEqual(result.manifest["schema_version"], version)
            for env in ("foreign", "absent"):
                with self.subTest(version=version, environment=env):
                    result.write(self.root, overwrite=True)
                    def foreign(manifest):
                        if env == "absent":
                            manifest.pop("environment")
                        else:
                            manifest["environment"]["numpy"] = "0.0"
                    self.mutate_json("manifest.json", foreign)
                    self.assertEqual(validate_evaluation_bundle(self.root).schema_version, version)

                    self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].update(inner_seed=2))
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    with self.assertRaisesRegex(ValueError, "inner seed differs from the scheduled fold"):
                        validate_evaluation_bundle(self.root)

                    self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].update(inner_seed=True))
                    with self.assertRaisesRegex(ValueError, "inner seed is outside the supported integer range"):
                        validate_evaluation_bundle(self.root)

                    # The outer seed alone is individually legal but the
                    # final derived inner seed exceeds the producer's bound.
                    def overflow(manifest):
                        manifest["config"]["random_state"] = 2**32 - 103
                        for fold, audit in enumerate(manifest["outer_folds"]):
                            audit["inner_seed"] = 2**32 - 102 + fold
                    self.mutate_json("manifest.json", overflow)
                    with self.assertRaisesRegex(ValueError, "cannot produce a valid inner seed schedule"):
                        validate_evaluation_bundle(self.root)

    def test_cli_replays_frozen_standard_candidate_winners(self):
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "x": range(8),
                              "y": [i * i + 1 for i in range(8)]})
        result = benchmark(frame, target="y", group="g", baselines=("ridge",),
                           outer_splits=2, inner_splits=2)
        result.write(self.root, overwrite=True)
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        honest = replay()
        self.assertEqual(honest.returncode, 0)
        self.assertIn("inner scores are not recomputed", honest.stdout)

        def change_winning_alpha(manifest):
            audit = manifest["outer_folds"][0]
            winner = audit["selected_candidate"]
            other = next(r["candidate"] for r in audit["inner_selection"] if r["candidate"] != winner)
            audit["selected_candidate"] = other
            audit["family_candidates"]["ridge"] = other

        self.mutate_json("manifest.json", change_winning_alpha)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("standard candidate winners", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Old narrow receipts without a retained ledger remain readable.
        self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].pop("inner_selection"))
        self.assertEqual(replay().returncode, 0)

        # The bounded JSON reader rejects huge integers before arithmetic.
        result.write(self.root, overwrite=True)
        def oversized_score(manifest):
            manifest["outer_folds"][0]["inner_selection"][0]["selection_score"] = 10**1000
        self.mutate_json("manifest.json", oversized_score)
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("JSON numeric token exceeds 100 characters", reply.stderr)
        self.assertNotIn("Traceback", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_bounds_duplicate_diagnostics_by_retained_labels(self):
        # Four equal targets but a 3:1 group imbalance: at most one
        # cross-group duplicate pattern, even though four rows can be flagged.
        frame = pd.DataFrame({"g": ["a", "a", "a", "b", "b", "c", "c", "d"],
                              "x": [1., 1., 1., 1., 2., 3., 4., 5.],
                              "y": [1., 1., 1., 1., 2., 3., 4., 5.]})
        result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                           outer_splits=2, inner_splits=2)
        result.write(self.root, overwrite=True)
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        source = result.manifest["data_diagnostics"]
        self.assertEqual(source["identical_feature_target_rows"], 4)
        self.assertEqual(source["identical_feature_target_rows_across_groups"], 4)
        self.assertEqual(source["cross_group_duplicate_patterns"], 1)
        for key, value in (("identical_feature_target_rows", 5),
                           ("cross_group_duplicate_patterns", 2)):
            with self.subTest(key=key):
                result.write(self.root, overwrite=True)
                self.mutate_json("manifest.json", lambda m: m["data_diagnostics"].update({key: value}))
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("duplicate diagnostics", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_replays_dummy_mean_from_outer_training_targets(self):
        from groupbench.model import GroupBenchRegressor

        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "x": range(8),
                              "y": [i * i + 1 for i in range(8)]})
        options = dict(target="y", group="g", baselines=("dummy",), outer_splits=2, inner_splits=2)
        benchmark(frame, **options).write(self.root, overwrite=True)
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        original = GroupBenchRegressor.predict_baselines

        def shifted_constant(estimator, features):
            predicted = original(estimator, features)["dummy"] + 1.0
            return {"dummy": predicted, "selected": predicted}

        with patch.object(GroupBenchRegressor, "predict_baselines", shifted_constant):
            # Writer recomputes all summaries and fresh checksums from the
            # shifted constants; only the documented predictor contradicts them.
            benchmark(frame, **options).write(self.root, overwrite=True)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("Dummy mean differs from retained training labels", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_binds_ordered_feature_schema_to_evaluation_config(self):
        from groupbench.evaluation import _evaluation_run_key

        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "voltage": range(8),
                              "temperature": [3., 1., 2., 4.] * 2, "y": range(8)})
        fit = benchmark(frame, target="y", group="g", features=("temperature", "voltage"),
                        baselines=("dummy",), outer_splits=2, inner_splits=2)
        fit.write(self.root, overwrite=True)
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)

        def change_order(manifest):
            manifest["config"]["features"].reverse()
            manifest["run_key"] = _evaluation_run_key(manifest["data_sha256"], manifest["config"])

        self.mutate_json("manifest.json", change_order)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("ordered feature schema", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        self.mutate_json("manifest.json", lambda m: m.pop("feature_schema"))
        self.assertEqual(replay().returncode, 0)

    def test_retained_feature_missing_counts_are_bounded_but_not_recomputed(self):
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "x": range(8),
                              "z": [None] * 8, "y": [float(i*i) for i in range(8)]})
        benchmark(frame, target="y", group="g", features=("x", "z"), baselines=("dummy",),
                  outer_splits=2, inner_splits=2).write(self.root, overwrite=True)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual([f["missing_count"] for f in manifest["feature_schema"]], [0, 8])
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

        for count in (9, -1, True, 3.0, None):
            with self.subTest(count=count):
                self.mutate_json("manifest.json", lambda m: m["feature_schema"][0].update(missing_count=count))
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "feature missing-count"):
                    validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Values consistent with shape are declarations; original features
        # cannot be reconstructed, and old records can omit the count.
        self.mutate_json("manifest.json", lambda m: m["feature_schema"][0].update(missing_count=3))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        self.mutate_json("manifest.json", lambda m: m["feature_schema"][0].pop("missing_count"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

    def test_cli_rejects_outer_test_group_in_inner_audit(self):
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)

        def replace_inner_group(manifest):
            outer = manifest["outer_folds"][0]
            expected = outer["train_groups"][0]
            leaked = outer["test_groups"][0]
            # All groups have equal size. Substitute throughout the inner
            # ledger, preserving sizes, disjointness and test coverage count.
            for inner in outer["inner_folds"]:
                for role in ("train_groups", "test_groups"):
                    inner[role] = sorted(leaked if g == expected else g for g in inner[role])

        self.mutate_json("manifest.json", replace_inner_group)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("inner group ledger", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_extended_v2_requires_writer_normalized_feature_types(self):
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2,
                              "x": range(8), "c": [False, True] * 4, "y": range(8)})
        fit = benchmark(frame, target="y", group="g", features=("x", "c"),
                        baselines=("group_balanced_ridge",),
                        outer_splits=2, inner_splits=2)
        fit.write(self.root, overwrite=True)
        original = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual([r["dtype"] for r in original["feature_schema"]], ["float64", "object"])
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

        mutations = [
            ("missing roster", lambda m: m.pop("feature_schema"), "ordered normalized feature roster"),
            ("missing dtype", lambda m: m["feature_schema"][0].pop("dtype"), "feature dtype"),
        ] + [
            (repr(dtype), lambda m, d=dtype: m["feature_schema"][0].update(dtype=d), "feature dtype")
            for dtype in ("int64", "string", "FLOAT64", "", None, True, ["float64"], {"dtype": "object"})
        ]
        for name, mutate, error in mutations:
            with self.subTest(name=name):
                def rewrite(m):
                    m.clear()
                    m.update(json.loads(json.dumps(original)))
                    mutate(m)
                self.mutate_json("manifest.json", rewrite)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                           side_effect=AssertionError("fit forbidden")):
                    with self.assertRaisesRegex(ValueError, error):
                        validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Older receipts without the normalized roster remain readable.
        self.results[0].write(self.root, overwrite=True)
        self.mutate_json("manifest.json", lambda m: m.pop("feature_schema"))
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.0")

    def test_same_environment_rejects_coherently_reordered_v2_inner_receipts(self):
        frame = pd.DataFrame({"g": ["c", "a", "d", "f", "e", "b"] * 2,
                              "x": range(12), "y": [i * i for i in range(12)]})
        result = benchmark(frame, target="y", group="g",
                           baselines=("group_balanced_ridge", "group_median"),
                           outer_splits=3, inner_splits=2, random_state=4)
        result.write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

        def swap_inner_receipts(manifest):
            audit = manifest["outer_folds"][0]
            audit["inner_folds"].reverse()
            for index, fold in enumerate(audit["inner_folds"]):
                fold["fold"] = index
            for record in audit["inner_selection"]:
                record["inner_fold_scores"].reverse()
                record["inner_fit_details"].reverse()
                for index, detail in enumerate(record["inner_fit_details"]):
                    detail["inner_fold"] = index

        self.mutate_json("manifest.json", swap_inner_receipts)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with patch("groupbench.model.GroupBenchRegressor._fit_prepared",
                   side_effect=AssertionError("fit forbidden")):
            with self.assertRaisesRegex(ValueError, "seeded inner fold assignment"):
                validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Old NumPy's seeded sampler is not assumed to reproduce the current
        # ordering. Structural and metric checks still run in this branch.
        self.mutate_json("manifest.json", lambda m: m["environment"].update(numpy="historical"))
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

    def test_foreign_environment_rejects_impossible_outer_loads(self):
        from collections import Counter
        from groupbench.evaluation import _score_outer_model

        # All fold predictions and summaries remain genuine for the constant
        # target; change the balanced 4/4/4 partition into 6/4/2 without leakage.
        self.constant.write(self.root, overwrite=True)
        payload = self.root / "predictions.csv"
        rows = list(csv.reader(io.StringIO(payload.read_text())))
        data = rows[1:]
        names = sorted({row[1] for row in data})
        membership = {g: 0 if i < 3 else 1 if i < 5 else 2
                      for i, g in enumerate(names)}
        fold_positions = [[] for _ in range(3)]
        group_counts = Counter(row[1] for row in data)
        groups = []
        for pos, row in enumerate(data):
            g = row[1]
            groups.append(g)
            fold = membership[g]
            row[2] = str(fold)
            fold_positions[fold].append(pos)
        with payload.open("w", newline="") as target:
            csv.writer(target).writerows(rows)

        def change_partition(manifest):
            manifest["environment"]["numpy"] = "historical"
            audits = []
            for fold in range(3):
                train = [g for g in names if membership[g] != fold]
                test = [g for g in names if membership[g] == fold]
                audits.append(dict(fold=fold, train_groups=train, test_groups=test,
                                   train_group_count=len(train), test_group_count=len(test),
                                   train_rows=sum(group_counts[g] for g in train),
                                   test_rows=sum(group_counts[g] for g in test),
                                   overlap_count=0))
            manifest["outer_folds"] = audits  # Narrow historical receipt.

        self.mutate_json("manifest.json", change_partition)
        import numpy as np
        label = np.asarray([3.0] * len(data))
        folds = [(np.asarray(positions), tuple(dict.fromkeys(groups[i] for i in positions)))
                 for positions in fold_positions]
        summary = _score_outer_model(label, label, np.asarray(groups, dtype=object), folds)
        self.mutate_json("summary.json", lambda m: m.update(models={"dummy": summary, "selected": summary}))
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        with self.assertRaisesRegex(ValueError, "outer held-out fold loads are impossible"):
            validate_evaluation_bundle(self.root)

    def test_foreign_environment_rejects_impossible_retained_inner_loads(self):
        for fit in self.results:
            with self.subTest(schema=fit.manifest["schema_version"]):
                fit.write(self.root, overwrite=True)

                def change_partition(manifest):
                    manifest["environment"]["numpy"] = "historical"
                    manifest["environment"]["scikit_learn"] = "historical"
                    audit = manifest["outer_folds"][0]
                    audit.pop("inner_selection")
                    groups = audit["train_groups"]
                    audit["inner_folds"] = [
                        dict(fold=fold, train_groups=train, test_groups=test,
                             train_group_count=len(train), test_group_count=len(test),
                             train_rows=2 * len(train), test_rows=2 * len(test),
                             overlap_count=0)
                        for fold, (train, test) in enumerate([
                            (groups[:1], groups[1:]), (groups[1:], groups[:1])])
                    ]

                self.mutate_json("manifest.json", change_partition)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                with self.assertRaisesRegex(ValueError, "inner held-out fold loads are impossible"):
                    validate_evaluation_bundle(self.root)

    def test_same_environment_rejects_renumbered_legacy_inner_folds(self):
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

        def renumber(manifest):
            one, two = manifest["outer_folds"][0]["inner_folds"]
            # Preserve aggregate reconstruction by moving complete fold
            # records and their scores together; only seeded membership differs.
            one["fold"], two["fold"] = 1, 0
            manifest["outer_folds"][0]["inner_folds"] = [two, one]
            for candidate in manifest["outer_folds"][0]["inner_selection"]:
                candidate["inner_fold_scores"].reverse()

        self.mutate_json("manifest.json", renumber)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "seeded inner fold assignment"):
            validate_evaluation_bundle(self.root)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        self.mutate_json("manifest.json", lambda m: m["environment"].update(numpy="0.0"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

        self.results[0].write(self.root, overwrite=True)
        self.mutate_json("manifest.json", lambda m: m["outer_folds"][0].pop("inner_folds"))
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 12)

    def test_cli_reconciles_standard_pooled_score_with_weighted_inner_folds(self):
        # Unequal group sizes distinguish group from row weighting.
        frame = pd.DataFrame({"g": list("aaaaaabbbbbccccddee"), "x": range(19),
                              "y": [float(i * i + 2) for i in range(19)]})
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        for objective in ("group_mae", "mae"):
            with self.subTest(objective=objective):
                fit = benchmark(frame, target="y", group="g", baselines=("dummy",),
                                outer_splits=2, inner_splits=2, objective=objective)
                fit.write(self.root, overwrite=True)
                self.assertEqual(replay().returncode, 0)

                def corrupt_score(manifest):
                    row = manifest["outer_folds"][0]["inner_selection"][0]
                    row["selection_score"] *= 1.5

                self.mutate_json("manifest.json", corrupt_score)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("pooled inner selection score", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_rejects_lossy_literal_integer_observations_and_predictions(self):
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        path = self.root / "predictions.csv"
        for sign in (1, -1):
            exact = sign * 2**53
            frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2,
                                  "x": range(8), "y": [exact] * 8})
            result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                               outer_splits=2, inner_splits=2)
            result.write(self.root, overwrite=True)
            self.assertEqual(replay().returncode, 0)
            header, first, *rest = path.read_text().splitlines()
            original = first.split(",")
            indexes = [header.split(",").index(name) for name in ("observed", "prediction_dummy")]
            for index in indexes:
                self.assertEqual(str(result.predictions.iloc[:, index].dtype), "float64")
                self.assertEqual(float(original[index]), exact)

            def write(fields):
                path.write_text("\n".join([header, ",".join(fields), *rest]) + "\n")
                self.rehash()

            for representation in (f"{exact:+d}", f"{exact:+.15e}"):
                with self.subTest(representation=representation):
                    fields = original.copy()
                    for index in indexes:
                        fields[index] = representation
                    write(fields)
                    self.assertEqual(replay().returncode, 0)

            for index in indexes:
                with self.subTest(sign=sign, column=index):
                    fields = original.copy()
                    fields[index] = f"{exact + sign:+d}"
                    write(fields)
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                    reply = replay()
                    self.assertEqual(reply.returncode, 2, reply.stderr)
                    self.assertIn("integer is not exactly representable", reply.stderr)
                    self.assertFalse(reply.stdout)
                    self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_requires_selected_predictions_to_match_declared_family_refit(self):
        from groupbench.model import GroupBenchRegressor

        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def cli():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(cli().returncode, 0)
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "x": range(8), "y": range(8)})
        original = GroupBenchRegressor.predict_baselines

        def mismatched_selected(estimator, features):
            predictions = original(estimator, features)
            return {**predictions, "selected": predictions["dummy"] + 1.}

        with patch.object(GroupBenchRegressor, "predict_baselines", mismatched_selected):
            result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                               outer_splits=2, inner_splits=2)
        result.write(self.root, overwrite=True)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        self.assertTrue(all(fold["selected_family"] == "dummy" for fold in result.manifest["outer_folds"]))
        self.assertTrue((result.predictions["prediction_selected"] != result.predictions["prediction_dummy"]).all())
        # The writer scored the changed selected column normally, so all
        # reported metrics agree with the changed retained rows.
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = cli()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("selected predictions differ from their declared family refit", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_requires_group_median_predictions_to_match_refit_constant(self):
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2, "x": range(8), "y": range(8)})
        result = benchmark(frame, target="y", group="g", baselines=("dummy", "group_median"),
                           outer_splits=2, inner_splits=2)
        result.write(self.root, overwrite=True)
        self.assertEqual(result.manifest["schema_version"], "1.2")
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)

        def change_constant(data):
            median = data["outer_folds"][0]["family_fit_details"]["group_median"]
            median["constant"] += 1.0

        self.mutate_json("manifest.json", change_constant)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("group-median refit constant", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_group_median_replays_only_outer_training_labels(self):
        from groupbench.baselines import GroupBalancedMedianRegressor

        frame = pd.DataFrame({
            "g": ["a"] * 5 + ["b"] * 2 + ["c"] * 3 + ["d"],
            "x": range(11), "y": [1., 4., 2., 3., 5., 20., 22., 40., 43., 42., 91.],
        })
        options = dict(target="y", group="g", baselines=("group_median",),
                       outer_splits=2, inner_splits=2)
        result = benchmark(frame, **options)
        result.write(self.root, overwrite=True)
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        original = GroupBalancedMedianRegressor.fit

        def wrong_constant(estimator, X, y, **kwargs):
            original(estimator, X, y, **kwargs)
            estimator.constant_ += 100.
            return estimator

        # The writer faithfully saves predictions, fit declarations, and
        # computed metrics for the wrong constant. Replay needs the labels.
        with patch.object(GroupBalancedMedianRegressor, "fit", wrong_constant):
            wrong = benchmark(frame, **options)
        wrong.write(self.root, overwrite=True)
        self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("group-median constant differs from retained training labels", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_cli_rejects_extended_seed_inconsistent_with_outer_fold_schedule(self):
        frame = pd.DataFrame({"g": list("abcdef") * 2, "d": ["1", "1", "2", "2", "3", "3"] * 2,
                              "x": range(12), "y": range(12)})
        command = [sys.executable, "-m", "groupbench.cli", "validate-evaluation-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        for version, options in (
            ("1.2", dict(baselines=("dummy", "group_median"), inner_splits=2, features=("x",))),
            ("1.3", dict(baselines=("dummy",), domain="d", inner_strategy="leave_one_domain_out",
                         inner_splits=None)),
        ):
            with self.subTest(version=version):
                result = benchmark(frame, target="y", group="g", outer_splits=3, random_state=7, **options)
                self.assertEqual(result.manifest["schema_version"], version)
                result.write(self.root, overwrite=True)
                self.assertEqual(replay().returncode, 0)

                def corrupt(manifest):
                    audit = manifest["outer_folds"]
                    audit[0]["inner_seed"] = audit[1]["inner_seed"]

                self.mutate_json("manifest.json", corrupt)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("inner seed differs from the scheduled fold", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_count_bool_null_model_and_fold_corruption(self):
        mutations = [('summary.json', lambda d: d['models']['selected']['overall'].update(n_rows=True)),
                     ('summary.json', lambda d: d['models']['selected']['overall'].update(r2=None)),
                     ('summary.json', lambda d: d['models'].pop('dummy')),
                     ('manifest.json', lambda d: d['outer_folds'][0].update(test_rows=0)),
                     ('manifest.json', lambda d: d.update(schema_id='binary.evaluation')),
                     ('manifest.json', lambda d: d.update(schema_version='9.0'))]
        for name, action in mutations:
            with self.subTest(name=name, action=action):
                self.results[0].write(self.root, overwrite=True)
                self.mutate_json(name, action)
                with self.assertRaises(ValueError): validate_evaluation_bundle(self.root)

    def test_missing_duplicate_row_header_nonfinite_and_crossfold_group(self):
        original = (self.root/'predictions.csv').read_text()
        rows = original.splitlines()
        altered = [ '\n'.join(rows[:-1]), '\n'.join(rows+[rows[-1]]),
                    original.replace('prediction_dummy', 'prediction_other'),
                    original.replace(',0.0,', ',NaN,', 1)]
        import csv
        records = list(csv.reader(io.StringIO(original)))
        records[1][2] = str((int(records[1][2])+1)%3)
        stream = io.StringIO(); csv.writer(stream).writerows(records); altered.append(stream.getvalue())
        for text in altered:
            with self.subTest(text=text[:80]):
                (self.root/'predictions.csv').write_text(text); self.rehash()
                with self.assertRaises(ValueError): validate_evaluation_bundle(self.root)

    def test_nonzero_csv_token_cannot_disappear_in_replay(self):
        frame = pd.DataFrame({'g': ['a', 'b', 'c', 'd'] * 2,
                              'x': range(8), 'y': [0.] * 8})
        zero = benchmark(frame, target='y', group='g', baselines=('dummy',),
                         outer_splits=2, inner_splits=2)
        zero.write(self.root, overwrite=True)
        path = self.root / "predictions.csv"
        original = path.read_text()
        header, row, *rest = original.splitlines()
        fields = row.split(",")
        for column in (3, 4):
            for token in ("1e-400", "-5E-9999999999"):
                with self.subTest(column=column, numeric_token=token):
                    mutated = list(fields)
                    self.assertEqual(float(mutated[column]), 0.)
                    mutated[column] = token
                    path.write_text("\n".join([header, ",".join(mutated), *rest]) + "\n")
                    self.rehash()
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    with self.assertRaisesRegex(ValueError, "underflows to zero"):
                        validate_evaluation_bundle(self.root)
        fields[3] = "-0E-400"
        path.write_text("\n".join([header, ",".join(fields), *rest]) + "\n")
        self.rehash()
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

        # A representable subnormal is valid; identical values have zero error.
        subnormal = [",".join(item.split(",")[:3] + ["5e-324"] * 3)
                     for item in [row, *rest]]
        path.write_text("\n".join([header, *subnormal]) + "\n")
        self.rehash()
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

    def test_perfect_r2_cannot_exceed_one_within_recompute_tolerance(self):
        # A transparent noiseless fixture gives nonconstant targets in
        # every group and emits a replayable perfect regression bundle.
        frame = pd.DataFrame({"g": ["a", "b", "c", "d"] * 2,
                              "x": range(8), "y": range(8)})
        def perfect(features):
            prediction = features["x"].to_numpy(dtype=float)
            return {"ridge": prediction, "selected": prediction}
        with patch("groupbench.model.GroupBenchRegressor.predict_baselines", side_effect=perfect):
            result = benchmark(frame, target="y", group="g", baselines=("ridge",),
                               outer_splits=2, inner_splits=2)
        result.write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        for location in ("overall", "per_fold", "per_group"):
            with self.subTest(location=location):
                result.write(self.root, overwrite=True)
                def corrupt(summary):
                    row = summary["models"]["selected"][location]
                    if isinstance(row, list):
                        row = row[0]
                    self.assertEqual(row["r2"], 1.0)
                    row["r2"] = math.nextafter(1.0, math.inf)
                self.mutate_json("summary.json", corrupt)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                with self.assertRaisesRegex(ValueError, "R2 must not exceed one"):
                    validate_evaluation_bundle(self.root)

    def test_checksum_symlink_and_bound(self):
        with patch('groupbench.evaluation_schema.MAX_CSV_BYTES', 8):
            with self.assertRaises(ValueError): validate_evaluation_bundle(self.root)
        p = self.root/'predictions.csv'; raw = p.read_bytes(); p.write_bytes(raw+b'\n')
        with self.assertRaises(ValueError): validate_evaluation_bundle(self.root)
        p.unlink(); other=self.root/'invented.csv'; other.write_bytes(raw); p.symlink_to(other)
        with self.assertRaises((ValueError, OSError)): validate_evaluation_bundle(self.root)

    def test_post_read_race_fails_even_when_buffer_hash_matches(self):
        from groupbench import evaluation_schema as module
        original = module._read_file
        def read_then_change(fd, name, limit, **kwargs):
            result = original(fd, name, limit, **kwargs)
            if name == 'manifest.json':
                path = self.root / name
                path.write_bytes(path.read_bytes() + b' ')
            return result
        with patch.object(module, '_read_file', side_effect=read_then_change):
            with self.assertRaisesRegex(ValueError, 'changed during validation'):
                validate_evaluation_bundle(self.root)

    def test_only_expected_payloads_read_no_model_or_source_access(self):
        from groupbench import evaluation_schema as module
        self.mutate_json('manifest.json', lambda d: d.update(source_path='/invented/not-to-be-read.csv'))
        original = module._read_file
        names = []
        def tracked(fd, name, limit, **kwargs):
            names.append(name)
            return original(fd, name, limit, **kwargs)
        with patch.object(module, '_read_file', side_effect=tracked), patch('groupbench.model.GroupBenchRegressor._fit_prepared', side_effect=AssertionError('fit forbidden')):
            validate_evaluation_bundle(self.root)
        self.assertEqual(names, ['checksums.json', 'manifest.json', 'summary.json', 'predictions.csv', 'report.html'])

    def test_tiny_positive_error_cannot_be_reported_as_zero_or_negative(self):
        frame = pd.DataFrame({'g': ['a', 'b', 'c', 'd'] * 2,
                              'x': range(8), 'y': [i * 1e-14 for i in range(8)]})
        result = benchmark(frame, target='y', group='g', baselines=('dummy',),
                           outer_splits=2, inner_splits=2, objective='mae')
        for location, field in (("overall", "group_mae"), ("per_fold", "group_rmse"),
                                ("per_group", "rmse")):
            for replacement in (0, -1e-14):
                with self.subTest(location=location, field=field, value=replacement):
                    result.write(self.root, overwrite=True)
                    def corrupt(summary):
                        row = summary["models"]["selected"][location]
                        if isinstance(row, list):
                            row = row[0]
                        self.assertGreater(row[field], 0)
                        self.assertLess(row[field], 1e-12)
                        row[field] = replacement
                    self.mutate_json("summary.json", corrupt)
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    with self.assertRaisesRegex(ValueError, "error magnitude sign or zero"):
                        validate_evaluation_bundle(self.root)

    def test_v2_matching_numpy_does_not_accept_order_of_magnitude_error_edits(self):
        units = 2.0 ** -50
        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * i * units for i in range(12)]})
        result = benchmark(frame, target="y", group="g",
                           baselines=("group_balanced_ridge", "dummy"), outer_splits=3, inner_splits=2)
        result.write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")
        for score, factor in (("mae", 0.1), ("rmse", 10.0), ("group_mae", 0.1)):
            with self.subTest(score=score, factor=factor):
                result.write(self.root, overwrite=True)
                def edit(summary):
                    metrics = summary["models"]["dummy"]["overall"]
                    self.assertGreater(metrics[score], 0)
                    self.assertLess(metrics[score], 1e-13)
                    metrics[score] *= factor
                self.mutate_json("summary.json", edit)
                self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "positive error magnitude.*relative replay tolerance"):
                    validate_evaluation_bundle(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
                self.mutate_json("manifest.json", lambda m: m["environment"].update(numpy="historical"))
                self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

        result.write(self.root, overwrite=True)
        self.mutate_json("summary.json", lambda s: s["models"]["dummy"]["overall"].update(
            mae=math.nextafter(s["models"]["dummy"]["overall"]["mae"], math.inf)))
        self.assertEqual(validate_evaluation_bundle(self.root).schema_version, "1.4")

    def test_writer_one_sided_tiny_bias_cannot_reverse_or_disappear(self):
        units = 2.0 ** -50
        frame = pd.DataFrame({"g": list("abcd") * 2, "x": range(8),
                              "y": [value * units for value in [0, 1, 8, 9] * 2]})
        result = benchmark(frame, target="y", group="g", baselines=("dummy",),
                           outer_splits=2, inner_splits=2, objective="mae")
        result.write(self.root, overwrite=True)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)
        for sign in (-1, 1):
            for multiplier in (-1, 0):
                with self.subTest(sign=sign, multiplier=multiplier):
                    result.write(self.root, overwrite=True)
                    def corrupt(summary):
                        metrics = summary["models"]["dummy"]["per_group"]
                        row = next(row for row in metrics if row["bias"] * sign > 0)
                        self.assertEqual(abs(row["bias"]), row["mae"])
                        self.assertLess(row["mae"], 1e-14)
                        row["bias"] *= multiplier
                    self.mutate_json("summary.json", corrupt)
                    self.assertEqual(verify_bundle(self.root).bundle_type, "evaluation")
                    with self.assertRaisesRegex(ValueError, "one-sided bias direction"):
                        validate_evaluation_bundle(self.root)

        # Complementary, equal-size folds produce a canceled pooled bias.
        # A harmless recorded rounding residual there remains compatible.
        result.write(self.root, overwrite=True)
        def rounding(summary):
            record = summary["models"]["dummy"]["overall"]
            self.assertEqual(record["bias"], 0)
            self.assertGreater(record["mae"], 0)
            record["bias"] = 1e-14
        self.mutate_json("summary.json", rounding)
        self.assertEqual(validate_evaluation_bundle(self.root).n_rows, 8)

    def test_exact_zero_sign_is_irrelevant_but_small_nonzero_is_not_a_zero(self):
        self.constant.write(self.root, overwrite=True)
        metrics = lambda data: data["models"]["selected"]["overall"]
        self.mutate_json("summary.json", lambda data: metrics(data).update(mae=-0.0))
        validate_evaluation_bundle(self.root)
        self.mutate_json("summary.json", lambda data: metrics(data).update(mae=1e-14))
        with self.assertRaisesRegex(ValueError, "error magnitude sign or zero"):
            validate_evaluation_bundle(self.root)

    def test_tolerance_and_cli(self):
        self.mutate_json('summary.json', lambda d: d['models']['selected']['overall'].update(mae=d['models']['selected']['overall']['mae']+1e-13))
        validate_evaluation_bundle(self.root)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(['validate-evaluation-bundle',str(self.root)]), 0)
        self.assertIn('not scientific validity', output.getvalue())


if __name__ == '__main__': unittest.main()
