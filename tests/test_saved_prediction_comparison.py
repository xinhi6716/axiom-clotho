"""Invented no-fit common-query comparisons; no real study inputs."""
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from groupbench import cli, saved_scoring as scoring
from groupbench.metrics import paired_absolute_error_difference, contrast_float
from test_saved_prediction_scoring import make_bundle, snapshot


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def amend(bundle, change):
    path = bundle / 'manifest.json'
    manifest = json.loads(path.read_text()); change(manifest)
    path.write_text(json.dumps(manifest))
    hashes = {name: digest((bundle / name).read_bytes()) for name in ('manifest.json', 'predictions.csv')}
    (bundle / 'checksums.json').write_text(json.dumps({'algorithm': 'sha256', 'files': hashes}))


class SavedPredictionComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.a, self.b = self.root / 'a', self.root / 'b'
        self.query, self.outcomes = self.root / 'query.csv', self.root / 'outcomes.csv'
        self.query.write_text('x,z,response\n1,4,99\n2,5,99\n3,6,99\n')
        self.outcomes.write_text('row_position,group,observed\n2,B,0\n0,A,0\n1,B,0\n')
        self.contract = dict(method_a='reference', method_b='candidate', target_column='response',
                             target_definition='invented response', target_unit='arbitrary units',
                             cohort_definition='three invented query rows',
                             row_mapping_definition='unchanged original query positions, no filtered or reordered rows',
                             group_definition='invented supplied categories, not independent units')
        self.build(self.a, (0, 0, 0)); self.build(self.b, (0, 2, 4))

    def build(self, bundle, predictions, version='1.0'):
        make_bundle(bundle, predictions, version)
        amend(bundle, lambda m: (m.update(prediction_source_file_sha256=digest(self.query.read_bytes())),
                                 m['config'].update(target='response')))

    def score(self, **changes):
        args = dict(run_a=self.a, run_b=self.b, query_csv=self.query,
                    outcomes_csv=self.outcomes, contract=self.contract)
        args.update(changes)
        return scoring.compare_saved_predictions(**args)

    def test_complete_reordered_cohort_weighting_and_provenance(self):
        before = snapshot(self.root); contract = copy.deepcopy(self.contract)
        result = self.score()
        self.assertEqual((result['n_rows'], result['n_groups'], result['omitted_rows']), (3, 2, 0))
        self.assertEqual(result['row_mean_absolute_error_b_minus_a'], 2)
        self.assertEqual(result['equal_group_mean_absolute_error_b_minus_a'], 1.5)
        self.assertEqual([r['absolute_error_b_minus_a'] for r in result['paired_rows']], [0, 2, 4])
        self.assertEqual([r['observed'] for r in result['paired_rows']], [0, 0, 0])  # not query.response
        self.assertFalse(result['physical_identity_verified']); self.assertFalse(result['provenance_verified'])
        self.assertTrue(result['query_bytes_match_both_manifest_declarations'])
        self.assertFalse(result['identical_bundle_hashes'])
        self.assertEqual(result['query_sha256'], digest(self.query.read_bytes()))
        self.assertEqual(result['outcomes_sha256'], digest(self.outcomes.read_bytes()))
        self.assertEqual(result['model_a'], scoring.score_saved_predictions(self.a, self.outcomes))
        self.assertEqual(result['model_b'], scoring.score_saved_predictions(self.b, self.outcomes))
        self.assertEqual(before, snapshot(self.root)); self.assertEqual(self.contract, contract)

    def test_query_eligibility_bounds_retained_range_and_unseen_unions(self):
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        training = pd.DataFrame({"x": [1.] * 6, "z": [2.] * 6,
                                 "g": "A A B B C C".split(), "response": range(6)})
        for kind in ("numeric", "categorical"):
            train = training if kind == "numeric" else training.assign(x="known-x", z="known-z")
            values = ("10", "20") if kind == "numeric" else ("new-x", "new-z")
            flag = ("numeric_outside_training_range" if kind == "numeric" else "unseen_category")
            for direction in ("under", "over"):
                with self.subTest(kind=kind, direction=direction):
                    x, z = values
                    body = (f"{x},,99\n,{z},99\n,,99\n" if direction == "under"
                            else f"{x},{z},99\n{x},{z},99\n,,99\n")
                    self.query.write_text("x,z,response\n" + body)
                    incoming, query_digest = cli._read_csv_with_hash(self.query)
                    fit_predict(train, incoming[["x", "z"]], target="response", group="g",
                                baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest
                                ).write(self.b, overwrite=True)
                    self.build(self.a, (0, 0, 0))
                    self.assertEqual(self.score()["n_rows"], 3)
                    current = json.loads((self.b / "manifest.json").read_text())
                    self.assertEqual(current["input_support"]["row_flag_counts"][flag], 2)
                    amended = 1 if direction == "under" else 3
                    amend(self.b, lambda m: m["input_support"]["row_flag_counts"].update({flag: amended}))
                    # The altered scalar remains feasible without query masks.
                    validate_prediction_bundle_schema(self.b)
                    before = snapshot(self.root)
                    with self.assertRaisesRegex(scoring.SavedScoringError, "support union.*retained query"):
                        self.score()
                    self.assertEqual(before, snapshot(self.root))
                    amend(self.b, lambda m: m["environment"].update(pandas="0.0"))
                    self.assertEqual(self.score()["n_rows"], 3)  # legacy byte binding still usable

    def test_normalized_query_replays_numeric_range_ties_and_union(self):
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        training = pd.DataFrame({"x": [2., 3., 4., 5., 6., 7.], "z": [2., 3., 4., 5., 6., 7.],
                                 "g": "A A B B C C".split(), "response": range(6)})
        flag = "numeric_outside_training_range"
        cases = (
            ("1,3,99\n1,3,99\n10,4,99\n", "below_training_min_count"),
            ("1,3,99\n10,3,99\n10,4,99\n", "above_training_max_count"),
            ("0,3,99\n3,0,99\n4,4,99\n", None),
        )
        for body, tied in cases:
            with self.subTest(tied=tied):
                self.query.write_text("x,z,response\n" + body)
                incoming, query_digest = cli._read_csv_with_hash(self.query)
                fit_predict(training, incoming[["x", "z"]], target="response", group="g",
                            baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest
                            ).write(self.b, overwrite=True)
                self.build(self.a, (0, 0, 0))
                self.assertEqual(self.score()["n_rows"], 3)

                def modify(manifest):
                    support = manifest["input_support"]
                    count = 2 if tied is not None else 1
                    if tied is not None:
                        self.assertEqual(support["features"][0][tied], 2)
                        support["features"][0][tied] = 1
                    support["row_flag_counts"][flag] = support["rows_with_any_flag"] = count

                amend(self.b, modify)
                validate_prediction_bundle_schema(self.b)
                expected = "numeric range.*ties" if tied is not None else "support union.*retained query"
                before = snapshot(self.root)
                with self.assertRaisesRegex(scoring.SavedScoringError, expected):
                    self.score()
                self.assertEqual(before, snapshot(self.root))
                amend(self.b, lambda m: m.pop("new_features_sha256"))
                self.assertEqual(self.score()["n_rows"], 3)  # historical masks-only receipt

    def test_normalized_query_requires_whole_category_unseen_counts(self):
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        self.query.write_text("x,z,response\nu,1,99\nu,1,99\nv,1,99\nv,1,99\nv,1,99\n")
        self.outcomes.write_text("row_position,group,observed\n" + "".join(
            f"{i},A,0\n" for i in range(5)))
        self.build(self.a, (0,) * 5)
        incoming, query_digest = cli._read_csv_with_hash(self.query)
        train = pd.DataFrame({"x": ["v", "seen"] * 3, "z": [1] * 6,
                              "g": "A A B B C C".split(), "response": range(6)})
        result = fit_predict(train, incoming[["x", "z"]], target="response", group="g",
                             baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest)
        result.write(self.b, overwrite=True)
        self.assertEqual(self.score()["n_rows"], 5)
        self.assertEqual(result.manifest["input_support"]["features"][0]["unseen_category_count"], 2)

        for count in (1, 4, 3):
            with self.subTest(count=count):
                result.write(self.b, overwrite=True)
                def modify(manifest):
                    support = manifest["input_support"]
                    support["features"][0]["unseen_category_count"] = count
                    support["row_flag_counts"]["unseen_category"] = support["rows_with_any_flag"] = count
                amend(self.b, modify)
                validate_prediction_bundle_schema(self.b)
                if count == 3:
                    # Feasible counts cannot recover the actual vocabulary.
                    self.assertEqual(self.score()["n_rows"], 5)
                else:
                    before = snapshot(self.root)
                    with self.assertRaisesRegex(scoring.SavedScoringError, "whole query categories"):
                        self.score()
                    self.assertEqual(before, snapshot(self.root))
                    amend(self.b, lambda m: m.pop("new_features_sha256"))
                    self.assertEqual(self.score()["n_rows"], 5)

    def test_category_count_bitset_matches_small_exhaustive_oracle(self):
        from itertools import product

        for weights in product(range(1, 4), repeat=4):
            possible = {sum(w for w, use in zip(weights, chosen) if use)
                        for chosen in product((False, True), repeat=len(weights))}
            for count in range(sum(weights) + 1):
                self.assertEqual(scoring._whole_category_count_possible(weights, count), count in possible)

    def test_normalized_query_rejects_impossible_any_flag_overlap(self):
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        training = pd.DataFrame({"x": [2., 3., 4., 5., 6., 7.], "z": [2., 3., 4., 5., 6., 7.],
                                 "g": "A A B B C C".split(), "response": range(6)})
        for body, count in (("1,,99\n3,3,99\n4,4,99\n", 1),
                            ("1,3,99\n3,,99\n4,4,99\n", 2)):
            with self.subTest(count=count):
                self.query.write_text("x,z,response\n" + body)
                incoming, query_digest = cli._read_csv_with_hash(self.query)
                result = fit_predict(training, incoming[["x", "z"]], target="response", group="g",
                                     baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest)
                result.write(self.b, overwrite=True)
                self.build(self.a, (0, 0, 0))
                self.assertEqual(self.score()["n_rows"], 3)
                self.assertEqual(result.manifest["input_support"]["rows_with_any_flag"], count)
                amend(self.b, lambda m: m["input_support"].update(rows_with_any_flag=3-count))
                validate_prediction_bundle_schema(self.b)
                before = snapshot(self.root)
                with self.assertRaisesRegex(scoring.SavedScoringError, "overall support union"):
                    self.score()
                self.assertEqual(before, snapshot(self.root))
                amend(self.b, lambda m: m.pop("new_features_sha256"))
                self.assertEqual(self.score()["n_rows"], 3)

    def test_normalized_query_accepts_both_feasible_category_overlap_counts(self):
        import pandas as pd
        from groupbench import fit_predict

        self.query.write_text("x,z,response\nu,1,99\nv,3,99\nw,4,99\n")
        incoming, query_digest = cli._read_csv_with_hash(self.query)
        self.build(self.a, (0, 0, 0))
        for vocabulary, count in ((["v", "w"], 1), (["u", "w"], 2)):
            with self.subTest(count=count):
                frame = pd.DataFrame({"x": vocabulary * 3, "z": range(2, 8),
                                      "g": "A A B B C C".split(), "response": range(6)})
                result = fit_predict(frame, incoming[["x", "z"]], target="response", group="g",
                                     baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest)
                result.write(self.b, overwrite=True)
                self.assertEqual(result.manifest["input_support"]["rows_with_any_flag"], count)
                self.assertEqual(self.score()["n_rows"], 3)

    def test_normalized_query_replays_singleton_numeric_training_support(self):
        import math
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        adjacent = math.nextafter(1.0, math.inf)
        two_ulps = math.nextafter(adjacent, math.inf)
        cases = (
            ("wide in-range band", (1., 2., 3.), 2., (0, 0), False),
            ("empty representable gap", (1., adjacent, 2.), 1., (1, 2), False),
            ("one representable value", (1., two_ulps, 2.), adjacent, (1, 2), True),
        )
        flag = "numeric_outside_training_range"
        for name, values, reference, (below, above), valid in cases:
            with self.subTest(name=name):
                self.query.write_text("x,z,response\n" + "".join(f"{x!r},1,99\n" for x in values))
                incoming, query_digest = cli._read_csv_with_hash(self.query)
                train = pd.DataFrame({"x": [reference] + [None] * 5,
                                      "g": "A A B B C C".split(), "response": range(6)})
                result = fit_predict(train, incoming[["x"]], target="response", group="g",
                                     baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest)
                result.write(self.b, overwrite=True)
                self.build(self.a, (0, 0, 0))
                self.assertEqual(self.score()["n_rows"], 3)
                self.assertEqual(result.manifest["input_support"]["features"][0]["training_missing_count"], 5)

                def alter(manifest):
                    support = manifest["input_support"]
                    support["features"][0].update(below_training_min_count=below, above_training_max_count=above)
                    support["row_flag_counts"][flag] = support["rows_with_any_flag"] = below + above

                amend(self.b, alter)
                validate_prediction_bundle_schema(self.b)
                if valid:
                    self.assertEqual(self.score()["n_rows"], 3)
                    continue
                before = snapshot(self.root)
                with self.assertRaisesRegex(scoring.SavedScoringError, "single observed training value"):
                    self.score()
                self.assertEqual(before, snapshot(self.root))
                amend(self.b, lambda m: m.pop("new_features_sha256"))
                self.assertEqual(self.score()["n_rows"], 3)

    def test_normalized_query_seen_categories_respect_training_row_capacity(self):
        import pandas as pd
        from groupbench import fit_predict, validate_prediction_bundle_schema

        labels = "aaaabbbccd"
        self.query.write_text("x,z,response\n" + "".join(f"{category},1,99\n" for category in labels))
        self.outcomes.write_text("row_position,group,observed\n" + "".join(
            f"{i},A,0\n" for i in range(len(labels))))
        self.build(self.a, (0,) * len(labels))
        incoming, query_digest = cli._read_csv_with_hash(self.query)
        train = pd.DataFrame({"x": ["a", "b", None, None, None, None],
                              "g": "A A B B C C".split(), "response": range(6)})
        result = fit_predict(train, incoming[["x"]], target="response", group="g",
                             baselines=("dummy",), inner_splits=2, prediction_source_sha256=query_digest)
        result.write(self.b, overwrite=True)
        self.assertEqual(result.manifest["input_support"]["features"][0]["training_missing_count"], 4)
        self.assertEqual(result.manifest["input_support"]["features"][0]["unseen_category_count"], 3)
        self.assertEqual(self.score()["n_rows"], 10)

        for count in (1, 2, 4):
            with self.subTest(unseen=count):
                result.write(self.b, overwrite=True)
                def edit(manifest):
                    support = manifest["input_support"]
                    support["features"][0]["unseen_category_count"] = count
                    support["row_flag_counts"]["unseen_category"] = support["rows_with_any_flag"] = count
                amend(self.b, edit)
                validate_prediction_bundle_schema(self.b)
                if count == 4:  # feasible: seen query labels a and c cover six rows
                    self.assertEqual(self.score()["n_rows"], 10)
                    continue
                before = snapshot(self.root)
                with self.assertRaisesRegex(scoring.SavedScoringError, "categorical training-row capacity"):
                    self.score()
                self.assertEqual(before, snapshot(self.root))
                amend(self.b, lambda m: m.pop("new_features_sha256"))
                self.assertEqual(self.score()["n_rows"], 10)

    def test_method_labels_have_distinct_unicode_scalar_identity(self):
        bad = dict(self.contract, method_a='\ud83d\ude00', method_b='\U0001f600')
        with self.assertRaisesRegex(scoring.SavedScoringError, 'Unicode scalar'):
            self.score(contract=bad)
        good = dict(self.contract, method_a='\U0001f600', method_b='\U0001f9ea')
        report = json.loads(json.dumps(self.score(contract=good)))
        self.assertEqual(report['contract'], good)

    def test_single_shared_reads_no_fits_or_training_sources(self):
        with patch.object(scoring, '_load_prediction_bundle', wraps=scoring._load_prediction_bundle) as bundles, \
             patch.object(scoring, '_read_outcomes', wraps=scoring._read_outcomes) as outcomes, \
             patch.object(scoring, '_outcomes', wraps=scoring._outcomes) as parse, \
             patch.object(cli, '_read_csv_with_hash', wraps=cli._read_csv_with_hash) as query, \
             patch('groupbench.model.GroupBenchRegressor.fit', side_effect=AssertionError('fit')), \
             patch('sklearn.pipeline.Pipeline.fit', side_effect=AssertionError('fit')), \
             patch('groupbench.prediction.fit_predict', side_effect=AssertionError('fit')):
            self.assertEqual(self.score()['fits_performed'], 0)
        self.assertEqual((bundles.call_count, outcomes.call_count, parse.call_count, query.call_count), (2, 1, 1, 1))

    def test_same_bundle_and_method_reversal(self):
        same = self.score(run_b=self.a)
        self.assertTrue(same['identical_bundle_hashes'])
        self.assertEqual(same['row_mean_absolute_error_b_minus_a'], 0)
        reverse = self.score(run_a=self.b, run_b=self.a)
        self.assertEqual(reverse['row_mean_absolute_error_b_minus_a'], -2)
        self.assertEqual(reverse['equal_group_mean_absolute_error_b_minus_a'], -1.5)

    def test_query_hash_required_on_both_bundles_and_no_override(self):
        for value in (None, '', '0' * 64, True, 'not-a-hash'):
            with self.subTest(value=value):
                amend(self.b, lambda m: m.update(prediction_source_file_sha256=value))
                with self.assertRaises(scoring.SavedScoringError): self.score()
        self.build(self.b, (0, 2, 4))
        self.query.write_text('x,z,response\n3,6,99\n2,5,99\n1,4,99\n')
        with self.assertRaises(scoring.SavedScoringError): self.score()
        with self.assertRaises(TypeError): self.score(ignore_source_hash=True)

    def test_query_roster_headers_and_missing_features(self):
        for text in ('x,z,response\n1,4,99\n', 'x,x,response\n1,4,99\n2,5,99\n3,6,99\n',
                     'q,z,response\n1,4,99\n2,5,99\n3,6,99\n'):
            with self.subTest(text=text):
                self.query.write_text(text)
                for bundle in (self.a, self.b):
                    amend(bundle, lambda m: m.update(prediction_source_file_sha256=digest(self.query.read_bytes())))
                with self.assertRaises(scoring.SavedScoringError): self.score()

    def test_all_versions_and_different_feature_subsets(self):
        for version in ('1.0', '1.1', '1.2', '1.3'):
            with self.subTest(version=version):
                self.build(self.b, (2, 2, 2) if version == "1.3" else (0, 2, 4), version)
                self.assertEqual(self.score()['row_mean_absolute_error_b_minus_a'], 2)
        self.build(self.b, (0, 2, 4))
        amend(self.b, lambda m: (m['config'].update(features=['z']),
                                 m.update(feature_schema=[{'name': 'z', 'dtype': 'float64'}], source_file_sha256='f' * 64)))
        self.assertEqual(self.score()['row_mean_absolute_error_b_minus_a'], 2)

    def test_target_and_contract_mismatches(self):
        for key in self.contract:
            bad = dict(self.contract); bad[key] = ''
            with self.subTest(key=key), self.assertRaises(scoring.SavedScoringError): self.score(contract=bad)
        for bad in (dict(self.contract, extra='x'), dict(self.contract, method_b='reference'),
                    dict(self.contract, target_column='different'), dict(self.contract, target_unit=1),
                    dict(self.contract, group_definition='\0'), dict(self.contract, method_a='a' * 257)):
            with self.assertRaises(scoring.SavedScoringError): self.score(contract=bad)
        amend(self.b, lambda m: m['config'].update(target='other'))
        with self.assertRaises(scoring.SavedScoringError): self.score()

    def test_incomplete_invalid_or_ambiguous_outcomes_reject(self):
        for rows in ('0,A,0\n1,B,0\n', '0,A,0\n0,A,0\n2,B,0\n',
                     '00,A,0\n1,B,0\n2,B,0\n', '0,A,0\n1,B,0\n3,B,0\n',
                     '0, ,0\n1,B,0\n2,B,0\n', '0,A,1e-999\n1,B,0\n2,B,0\n',
                     '0,A,9007199254740993\n1,B,0\n2,B,0\n'):
            with self.subTest(rows=rows):
                self.outcomes.write_text('row_position,group,observed\n' + rows)
                with self.assertRaises(scoring.SavedScoringError): self.score()

    def test_prediction_integer_loss_and_underflow_rejected_on_either_side(self):
        for bundle in (self.a, self.b):
            for token in ('9007199254740993', '1e-999'):
                with self.subTest(bundle=bundle, token=token):
                    self.build(bundle, (token, 0, 0))
                    with self.assertRaises(scoring.SavedScoringError): self.score()
            self.build(bundle, (0, 0, 0))

    def test_large_common_target_retains_exact_paired_contrast(self):
        self.build(self.a, (1, 1, 1)); self.build(self.b, (2, 2, 2))
        self.outcomes.write_text('row_position,group,observed\n0,A,1e20\n1,B,1e20\n2,B,1e20\n')
        result = self.score()
        self.assertEqual(result['model_a']['overall']['mae'], result['model_b']['overall']['mae'])
        self.assertEqual(result['row_mean_absolute_error_b_minus_a'], -1)
        self.assertEqual(result['equal_group_mean_absolute_error_b_minus_a'], -1)

    def test_exact_group_and_pooled_sums_preserve_large_cancellation(self):
        tokens = ["-18014398509481984", "-1", "18014398509481984", "-2e-151", "-2", "1"]
        labels = ["large", "large", "large", "small", "other", "other"]
        target = 2**58
        self.query.write_text("x,z,response\n" + "".join(f"{i},0,0\n" for i in range(6)))
        self.outcomes.write_text("row_position,group,observed\n" + "".join(
            f"{i},{labels[i]},{target}\n" for i in (5, 2, 0, 1, 3, 4)))
        self.build(self.a, (0,) * len(tokens))
        self.build(self.b, tokens)
        report = self.score()
        # All predictions are strictly below the common target. The exact
        # absolute-error difference therefore equals the negative prediction.
        oracle = [-Fraction.from_float(float(token)) for token in tokens]
        groups = {label: [delta for key, delta in zip(labels, oracle) if key == label]
                  for label in set(labels)}
        group_means = {label: sum(values) / len(values) for label, values in groups.items()}
        self.assertEqual([r["absolute_error_b_minus_a"].hex() for r in report["paired_rows"]],
                         [float(delta).hex() for delta in oracle])
        self.assertEqual(report["row_mean_absolute_error_b_minus_a"].hex(),
                         float(sum(oracle) / len(oracle)).hex())
        self.assertEqual(report["equal_group_mean_absolute_error_b_minus_a"].hex(),
                         float(sum(group_means.values()) / len(groups)).hex())
        self.assertEqual(
            [(r["group"], float.hex(r["mean_absolute_error_b_minus_a"]), r["n_rows"])
             for r in report["per_group"]],
            [(label, float(group_means[label]).hex(), len(groups[label])) for label in sorted(groups)])

    def test_positive_paired_aggregate_cannot_round_to_false_zero(self):
        self.build(self.a, (0, 0, 0))
        self.build(self.b, ("-5e-324", 0, 0))
        self.outcomes.write_text("row_position,group,observed\n0,A,1\n1,B,1\n2,B,1\n")
        with self.assertRaisesRegex(scoring.SavedScoringError, "Paired contrast arithmetic"):
            self.score()

    def test_literal_groups_and_outcome_reordering(self):
        self.outcomes.write_text('row_position,group,observed\n2,1,0\n0,01,0\n1,1,0\n')
        first = self.score()
        self.outcomes.write_text('row_position,group,observed\n1,1,0\n0,01,0\n2,1,0\n')
        second = self.score()
        self.assertEqual(first['paired_rows'], second['paired_rows'])
        self.assertEqual(first['per_group'], second['per_group'])
        self.assertEqual([r['group'] for r in first['per_group']], ['01', '1'])

    def test_retained_prediction_bytes_not_reopened_after_validation(self):
        original = scoring._load_prediction_bundle
        def replace_after_loading(path):
            loaded = original(path)
            (Path(path) / 'predictions.csv').write_text('PRIVATE_INVALID_REPLACEMENT')
            return loaded
        with patch.object(scoring, '_load_prediction_bundle', side_effect=replace_after_loading):
            self.assertEqual(self.score()['row_mean_absolute_error_b_minus_a'], 2)

    def test_shared_arithmetic_exact_oracle_and_conversion_bounds(self):
        self.assertEqual(paired_absolute_error_difference(1, 2, 1e20), Fraction(-1))
        for value in (Fraction(1, 10**1000), Fraction(10**1000)):
            with self.assertRaises(ValueError): contrast_float(value)
        self.assertEqual(contrast_float(Fraction()), 0)


if __name__ == '__main__':
    unittest.main()
