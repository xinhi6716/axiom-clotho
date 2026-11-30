"""Hand-authored saved declarations, no fits or scientific performance evidence."""
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from groupbench.evaluation_schema import _check, validate_evaluation_bundle
from groupbench.prediction_schema import (
    _metadata, validate_prediction_bundle_schema, _DOMAIN_GRID_V1,
)
from groupbench.verification import verify_bundle

FAMILY = "group_balanced_ridge"
SIZES = {"a": 1, "b": 2, "c": 1, "d": 2, "e": 1, "f": 2}
GRID = {
    "dummy": [("dummy_mean", {"strategy": "mean"})],
    "ridge": [("ridge_alpha_0.1", {"alpha": 0.1}), ("ridge_alpha_1", {"alpha": 1.0}), ("ridge_alpha_10", {"alpha": 10.0})],
    "extra_trees": [("extra_trees_depth_6", {"max_depth": 6, "n_estimators": 64, "min_samples_leaf": 2}),
                    ("extra_trees_depth_none", {"max_depth": None, "n_estimators": 64, "min_samples_leaf": 2})],
    "group_median": [("group_median_lower", {})],
    "nystroem_ridge": [("nystroem_ridge_alpha_0.1", {"alpha": 0.1, "rank_cap": 64}),
                       ("nystroem_ridge_alpha_1", {"alpha": 1.0, "rank_cap": 64}),
                       ("nystroem_ridge_alpha_10", {"alpha": 10.0, "rank_cap": 64})],
    FAMILY: [("group_balanced_ridge_alpha_0.1", {"alpha": 0.1}),
             ("group_balanced_ridge_alpha_1", {"alpha": 1.0}),
             ("group_balanced_ridge_alpha_10", {"alpha": 10.0})],
}
OPTIONAL = ("group_median", "nystroem_ridge", FAMILY)


def details(family, sizes, alpha, seed):
    n, g = sum(sizes.values()), len(sizes)
    base = {"training_rows": n, "transformed_features": 1}
    if family == FAMILY:
        return base | {"implementation": "group-balanced-ridge-v1", "training_groups": g,
            "alpha": alpha, "solver": "lsqr", "tol": 1e-4, "max_iter": None,
            "fit_intercept": True, "copy_X": True, "positive": False, "threads": 1,
            "fitting_loss": "weighted_squared_error", "weight_rule": "equal_training_group_then_equal_row",
            "normalization": "sum_training_rows", "preprocessing_weighting": "unweighted_training_rows",
            "min_training_group_size": min(sizes.values()), "max_training_group_size": max(sizes.values()),
            "min_row_weight": n / (g * max(sizes.values())),
            "max_row_weight": n / (g * min(sizes.values())), "sum_row_weights": float(n)}
    if family == "group_median":
        return base | {"implementation": "group-balanced-lower-median-v1", "training_groups": g,
            "constant": 0.0, "weight_rule": "equal_training_group_then_equal_row", "tie_break": "lower_observed_target"}
    if family == "nystroem_ridge":
        return base | {"implementation": "bounded-nystroem-rbf-ridge-v1", "rank_cap": 64,
            "effective_n_components": min(64, n), "gamma_policy": "inverse_transformed_width", "gamma": 1.0,
            "random_state": seed, "basis_sampling": "uniform_training_rows_without_replacement",
            "basis_indices_sha256": "0" * 64, "alpha": alpha, "solver": "svd", "threads": 1,
            "training_map_bytes": n * min(n, 64) * 8, "map_byte_limit": 16 * 1024 * 1024}
    raise AssertionError("not an optional family")


def config(baselines):
    return {"target": "y", "group": "g", "features": ["x"], "inner_splits": 2,
            "random_state": 0, "baselines": list(baselines), "selection_objective": "group_mae",
            "categorical_encoding": "legacy-v1", "threads": 1,
            "candidates": [{"name": name, "family": family, "params": deepcopy(params)}
                           for family in baselines for name, params in GRID[family]]}


def audit(sizes, test, fold):
    train = sorted(set(sizes) - set(test))
    return {"fold": fold, "train_rows": sum(sizes[g] for g in train),
            "test_rows": sum(sizes[g] for g in test), "train_group_count": len(train),
            "test_group_count": len(test), "overlap_count": 0,
            "train_groups": train, "test_groups": sorted(test)}


def selection(sizes, conf, seed):
    group_ids = sorted(sizes)
    half = len(group_ids) // 2
    folds = [audit(sizes, group_ids[:half], 0), audit(sizes, group_ids[half:], 1)]
    records, final, winners = [], {}, {}
    for index, candidate in enumerate(conf["candidates"]):
        family, params = candidate["family"], candidate["params"]
        record = {"candidate": candidate["name"], "family": family, "params": deepcopy(params),
                  "objective": conf["selection_objective"], "selection_score": float(index + 1),
                  "inner_fold_scores": [float(index + 1), float(index + 1)]}
        if family in OPTIONAL:
            record["inner_fit_details"] = [{"inner_fold": i, "train_rows": f["train_rows"],
                "test_rows": f["test_rows"], "details": details(family,
                    {g: sizes[g] for g in f["train_groups"]}, params.get("alpha"), seed)} for i, f in enumerate(folds)]
        records.append(record)
        if family not in winners:
            winners[family] = candidate["name"]
            if family in OPTIONAL:
                final[family] = details(family, sizes, params.get("alpha"), seed)
    return {"inner_folds": folds, "inner_selection": records, "family_fit_details": final,
            "family_candidates": winners, "selected_candidate": records[0]["candidate"],
            "selected_family": records[0]["family"]}


def prediction_fixture(baselines=(FAMILY,), sizes=None):
    sizes = SIZES if sizes is None else sizes
    n_rows = sum(sizes.values())
    conf = config(baselines)
    return {"mode": "fit_predict", "schema_version": "1.5",
        "protocol": "group-fit-predict-extended-families-v2",
        "capabilities": [f + "-v1" for f in OPTIONAL if f in baselines],
        "config": conf, "n_training_rows": n_rows, "n_training_groups": len(sizes), "n_predictions": 2,
        "feature_schema": [{"name": "x", "dtype": "float64"}],
        "input_support": {"schema_version": "1.0", "reference": "full_training_features_before_imputation",
            "action": "diagnostic_only_no_input_changes", "n_training_rows": n_rows, "n_prediction_rows": 2,
            "rows_with_any_flag": 0, "row_flag_counts": {"missing_value": 0,
                "numeric_outside_training_range": 0, "unseen_category": 0,
                "non_missing_value_in_all_missing_training_feature": 0},
            "features": [{"name": "x", "kind": "numeric", "training_missing_count": 0,
                "training_support": "observed_non_missing_values", "prediction_missing_count": 0,
                "prediction_non_missing_without_training_values_count": 0,
                "below_training_min_count": 0, "above_training_max_count": 0}]},
        **selection(sizes, conf, 0)}


def evaluation_fixture(baselines=(FAMILY,)):
    conf = config(baselines) | {"outer_splits": 3}
    names = list(baselines) + ["selected"]
    folds = [audit(SIZES, pair, fold) for fold, pair in enumerate((("a", "b"), ("c", "d"), ("e", "f")))]
    for fold, record in enumerate(folds):
        record.update(inner_seed=fold + 1, **selection({g: SIZES[g] for g in record["train_groups"]}, conf, fold + 1))
        if "group_median" in baselines:
            # Retained labels are all zero, so the verifiably constant median
            # predictor wins with zero error in every inner holdout.
            median = next(row for row in record["inner_selection"] if row["family"] == "group_median")
            median.update(selection_score=0.0, inner_fold_scores=[0.0, 0.0])
            record.update(selected_candidate=median["candidate"], selected_family="group_median")
    manifest = {"schema_version": "1.4", "protocol": "nested-group-kfold-extended-families-v2",
                "capabilities": [f + "-v1" for f in OPTIONAL if f in baselines],
                "n_rows": 9, "n_groups": 6, "config": conf, "outer_folds": folds}
    def metrics(n):
        return {"n_rows": n, "mae": 0.0, "rmse": 0.0, "r2": None, "bias": 0.0}
    # Zero observations/predictions keep the metric fixture independently simple.
    def grouped(n, g):
        return metrics(n) | {"n_groups": g, "group_mae": 0.0, "group_rmse": 0.0, "worst_group_mae": 0.0}
    model = {"overall": grouped(9, 6),
             "per_group": [{"group": g, **metrics(n)} for g, n in SIZES.items()],
             "per_fold": [{"fold": i, **grouped(3, 2)} for i in range(3)]}
    summary = {"schema_version": "1.4", "protocol": manifest["protocol"], "capabilities": manifest["capabilities"][:],
               "selection_objective": "group_mae", "primary_entry": "selected",
               "models": {name: deepcopy(model) for name in names}}
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["row_position", "group", "outer_fold", "observed"] + ["prediction_" + name for name in names])
    position = 0
    for group_index, (g, count) in enumerate(SIZES.items()):
        for _ in range(count):
            writer.writerow([position, g, group_index // 2, 0.0] + [0.0] * len(names))
            position += 1
    return manifest, summary, stream.getvalue().encode()


def write_bundle(directory, manifest, summary=None, raw=b"row_position,prediction\n0,0.0\n1,0.0\n"):
    payloads = {"manifest.json": json.dumps(manifest).encode(), "predictions.csv": raw}
    if summary is not None:
        payloads.update({"summary.json": json.dumps(summary).encode(), "report.html": b"<p>Handwritten fixture</p>"})
    for name, content in payloads.items():
        (directory / name).write_bytes(content)
    (directory / "checksums.json").write_text(json.dumps({"algorithm": "sha256", "files": {
        name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}}))


class GroupBalancedRidgeSchemaTests(unittest.TestCase):
    def test_emitted_bundles_match_strict_contracts(self):
        # Tiny fixed integration fixture, not random draws or a model comparison.
        import pandas as pd
        from groupbench import benchmark, fit_predict
        frame = pd.DataFrame({"g": ["a", "b", "b", "c", "d", "d", "e", "f", "f"],
                              "x": [0., 1., 2., 3., 4., 5., 6., 7., 8.],
                              "y": [0., 2., 1., 4., 3., 5., 7., 6., 8.]})
        for families, objective, encoding in [((FAMILY,), "group_mae", "legacy-v1"),
                (("dummy", FAMILY, "ridge", "extra_trees", "group_median", "nystroem_ridge"), "mae", "distinct-v2")]:
            options = dict(target="y", group="g", inner_splits=2, baselines=families,
                           objective=objective, categorical_encoding=encoding)
            result = fit_predict(frame, frame[["x"]].iloc[:2], **options)
            self.assertEqual(_metadata(result.manifest)[0], "1.5")
            result = benchmark(frame, outer_splits=3, **options)
            self.assertEqual(_check(result.manifest, result.summary, result.predictions.to_csv(index=False).encode())[0], "1.4")

    def test_declared_zero_pool_requires_zero_fold_losses_in_both_artifacts(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12), "y": [0.] * 12})
        opts = dict(target="y", group="g", baselines=(FAMILY,), inner_splits=2)
        runs = ((fit_predict(frame, frame[["x"]].iloc[:2], **opts), validate_prediction_bundle_schema),
                (benchmark(frame, outer_splits=3, **opts), validate_evaluation_bundle))
        for result, validate in runs:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result.write(root)
                validate(root)
                saved = json.loads((root / "manifest.json").read_text())
                summary = getattr(result, "summary", None)
                raw = (root / "predictions.csv").read_bytes()
                for fold_scores, score, accepted in (([5e-15, 0.0], 0.0, False),
                                                      ([0.0, 0.0], 5e-15, False),
                                                      ([5e-324, 5e-324], 5e-324, True)):
                    manifest = deepcopy(saved)
                    location = manifest if summary is None else manifest["outer_folds"][0]
                    record = location["inner_selection"][-1]
                    record.update(inner_fold_scores=fold_scores, selection_score=score)
                    write_bundle(root, manifest, summary, raw)
                    verify_bundle(root)
                    if accepted:
                        validate(root)
                    else:
                        before = {p.name: p.read_bytes() for p in root.iterdir()}
                        with self.assertRaisesRegex(ValueError, "selection score differs from its pooled fold"):
                            validate(root)
                        self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_writer_small_positive_fold_and_pooled_scores_remain_valid(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * 1e-140 for i in range(12)]})
        opts = dict(target="y", group="g", baselines=(FAMILY,), inner_splits=2)
        runs = ((fit_predict(frame, frame[["x"]].iloc[:2], **opts), validate_prediction_bundle_schema),
                (benchmark(frame, outer_splits=3, **opts), validate_evaluation_bundle))
        for result, validate in runs:
            ledger = result.manifest.get("inner_selection")
            if ledger is None:
                ledger = result.manifest["outer_folds"][0]["inner_selection"]
            for record in ledger:
                self.assertTrue(0 < record["selection_score"] < 1e-135)
                self.assertTrue(all(0 < score < 1e-135 for score in record["inner_fold_scores"]))
            with tempfile.TemporaryDirectory() as root:
                result.write(root)
                validate(root)

    def test_v2_evaluation_fit_width_respects_retained_categorical_sparsity(self):
        import pandas as pd
        from groupbench import benchmark

        targets = {"g": list("abcdef") * 2, "y": [i * i for i in range(12)]}
        for category, impossible_width in (([None] * 12, 2), (["only"] + [None] * 11, 3)):
            frame = pd.DataFrame(targets | {"category": pd.Series(category, dtype=object)})
            for encoding in ("legacy-v1", "distinct-v2"):
                with self.subTest(width=impossible_width, encoding=encoding):
                    result = benchmark(frame, target="y", group="g", baselines=(FAMILY,),
                                       outer_splits=3, inner_splits=2, categorical_encoding=encoding)
                    with tempfile.TemporaryDirectory() as directory:
                        root = Path(directory)
                        result.write(root)
                        self.assertEqual(validate_evaluation_bundle(root).n_rows, 12)
                        manifest = json.loads((root / "manifest.json").read_text())
                        self.assertEqual(manifest["feature_schema"][0]["dtype"], "object")
                        self.assertEqual(manifest["feature_schema"][0]["missing_count"], category.count(None))
                        raw = (root / "predictions.csv").read_bytes()
                        audit = manifest["outer_folds"][0]
                        for details_kind in ("inner", "final"):
                            with self.subTest(details_kind=details_kind):
                                changed = deepcopy(manifest)
                                altered = changed["outer_folds"][0]
                                if details_kind == "inner":
                                    for r in altered["inner_selection"]:
                                        r["inner_fit_details"][0]["details"]["transformed_features"] = impossible_width
                                else:
                                    altered["family_fit_details"][FAMILY]["transformed_features"] = impossible_width
                                self.assertLessEqual(impossible_width, audit["inner_folds"][0]["train_rows"])
                                write_bundle(root, changed, result.summary, raw)
                                verify_bundle(root)
                                with self.assertRaisesRegex(ValueError, "preprocessing width.*feature roster"):
                                    validate_evaluation_bundle(root)
                                # Missing counts were not present on every legacy artifact.
                                changed["feature_schema"][0].pop("missing_count")
                                if details_kind == "inner":
                                    # Removing counts drops the global cardinality cap, but
                                    # the final slice still cannot be narrower than a subset.
                                    altered["family_fit_details"][FAMILY]["transformed_features"] = impossible_width
                                write_bundle(root, changed, result.summary, raw)
                                self.assertEqual(validate_evaluation_bundle(root).n_rows, 12)

    def test_v2_width_uses_nested_complementarity_in_both_public_validators(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 2, "category": list("aabbcc") * 2,
                              "x": list(range(12)), "y": [i * i for i in range(12)]})
        opts = dict(target="y", group="g", baselines=(FAMILY,), inner_splits=3)
        runs = ((fit_predict(frame, frame[["category", "x"]].iloc[:2], **opts),
                 validate_prediction_bundle_schema),
                (benchmark(frame, outer_splits=2, **opts), validate_evaluation_bundle))
        for result, validate in runs:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result.write(root)
                validate(root)
                pristine = json.loads((root / "manifest.json").read_text())
                summary = getattr(result, "summary", None)
                raw = (root / "predictions.csv").read_bytes()
                # Each edited width fits its own row count and feature profile.
                # All candidate records sharing an inner slice agree.
                for inner_width, final_width, message in (
                    (3, 2, "incompatible across nested"),
                    (2, 4, "cover the final slice"),
                ):
                    with self.subTest(validator=validate, inner=inner_width, final=final_width):
                        manifest = deepcopy(pristine)
                        audit = manifest if summary is None else manifest["outer_folds"][0]
                        audit["family_fit_details"][FAMILY]["transformed_features"] = final_width
                        for record in audit["inner_selection"]:
                            for fit in record["inner_fit_details"]:
                                fit["details"]["transformed_features"] = inner_width
                        write_bundle(root, manifest, summary, raw)
                        verify_bundle(root)
                        with self.assertRaisesRegex(ValueError, message):
                            validate(root)

    def test_v2_fit_width_must_be_feasible_for_retained_features(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        numeric = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                                "y": [i * i for i in range(12)]})
        mixed = numeric.assign(category=["c" + str(i % 5) for i in range(12)])
        for frame, bad_width in ((numeric, 2), (mixed, 1), (mixed, 14)):
            features = [name for name in frame if name not in ("g", "y")]
            opts = dict(target="y", group="g", baselines=(FAMILY,), inner_splits=2)
            cases = ((fit_predict(frame, frame[features].iloc[:2], **opts),
                      validate_prediction_bundle_schema),
                     (benchmark(frame, outer_splits=3, **opts), validate_evaluation_bundle))
            for result, validate in cases:
                for level in ("refit", "inner"):
                    with self.subTest(features=features, width=bad_width, validator=validate, level=level):
                        with tempfile.TemporaryDirectory() as directory:
                            root = Path(directory)
                            result.write(root)
                            validate(root)
                            manifest = json.loads((root / "manifest.json").read_text())
                            summary = getattr(result, "summary", None)
                            raw = (root / "predictions.csv").read_bytes()
                            audit = manifest if summary is None else manifest["outer_folds"][0]
                            if level == "refit":
                                audit["family_fit_details"][FAMILY]["transformed_features"] = bad_width
                            else:
                                for record in audit["inner_selection"]:
                                    record["inner_fit_details"][0]["details"]["transformed_features"] = bad_width
                            write_bundle(root, manifest, summary, raw)
                            verify_bundle(root)
                            with self.assertRaisesRegex(ValueError, "preprocessing width.*feature roster"):
                                validate(root)

    def test_v2_shared_slices_require_same_kernel_basis_across_alphas(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12),
                              "y": [i * i for i in range(12)]})
        opts = dict(target="y", group="g", baselines=(FAMILY, "nystroem_ridge"), inner_splits=2)
        runs = ((fit_predict(frame, frame[["x"]].iloc[:2], **opts), validate_prediction_bundle_schema),
                (benchmark(frame, outer_splits=3, **opts), validate_evaluation_bundle))
        for result, validate in runs:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result.write(root)
                validate(root)
                saved = json.loads((root / "manifest.json").read_text())
                summary = getattr(result, "summary", None)
                raw = (root / "predictions.csv").read_bytes()
                location = saved if summary is None else saved["outer_folds"][0]
                kernels = [item["inner_fit_details"][0]["details"]
                           for item in location["inner_selection"] if item["family"] == "nystroem_ridge"]
                digests = {detail["basis_indices_sha256"] for detail in kernels}
                self.assertEqual(len(digests), 1)
                different = "0" * 64 if "0" * 64 not in digests else "1" * 64
                kernels[1]["basis_indices_sha256"] = different
                write_bundle(root, saved, summary, raw)
                verify_bundle(root)
                before = {path.name: path.read_bytes() for path in root.iterdir()}
                with self.assertRaisesRegex(ValueError, "kernel basis differs across alpha candidates"):
                    validate(root)
                self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

                # Consistency does not authenticate actual indices. An
                # alternative digest across all equal-size fits can agree.
                for record in location["inner_selection"]:
                    if record["family"] == "nystroem_ridge":
                        for item in record["inner_fit_details"]:
                            item["details"]["basis_indices_sha256"] = different
                write_bundle(root, saved, summary, raw)
                validate(root)

    def test_v2_equal_size_inner_fits_share_relative_kernel_indices(self):
        import pandas as pd
        from groupbench import benchmark, fit_predict

        # Different rows and categorical vocabularies can keep the same
        # relative sample indices when seed and training row count agree.
        frame = pd.DataFrame({"g": list("abcdef") * 2,
                              "x": list("abcdef") + list("ghijkl"), "y": [i * i for i in range(12)]})
        opts = dict(target="y", group="g", baselines=(FAMILY, "nystroem_ridge"), inner_splits=2)
        runs = ((fit_predict(frame, frame[["x"]].head(2), **opts), validate_prediction_bundle_schema),
                (benchmark(frame, outer_splits=3, **opts), validate_evaluation_bundle))
        for result, validate in runs:
            with self.subTest(validator=validate):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    result.write(root)
                    validate(root)
                    saved = json.loads((root / "manifest.json").read_text())
                    summary = getattr(result, "summary", None)
                    raw = (root / "predictions.csv").read_bytes()
                    selection = saved if summary is None else saved["outer_folds"][0]
                    a, b = selection["inner_folds"]
                    self.assertEqual(a["train_rows"], b["train_rows"])
                    self.assertNotEqual(a["train_groups"], b["train_groups"])
                    kernels = [record["inner_fit_details"] for record in selection["inner_selection"]
                               if record["family"] == "nystroem_ridge"]
                    field = "basis_indices_sha256"
                    original = {item["details"][field] for pair in kernels for item in pair}
                    self.assertEqual(len(original), 1)
                    different = "0" * 64 if "0" * 64 not in original else "1" * 64
                    for pair in kernels:
                        pair[0]["details"][field] = different
                    write_bundle(root, saved, summary, raw)
                    verify_bundle(root)
                    before = {path.name: path.read_bytes() for path in root.iterdir()}
                    with self.assertRaisesRegex(ValueError, "kernel basis differs across equal-size inner fits"):
                        validate(root)
                    self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

    def test_new_versions_combinations_objectives_and_encodings(self):
        for families in [(FAMILY,), ("dummy", FAMILY), (FAMILY, "ridge", "extra_trees", "group_median", "nystroem_ridge")]:
            for encoding in ("legacy-v1", "distinct-v2"):
                pred = prediction_fixture(families)
                pred["config"]["categorical_encoding"] = encoding
                self.assertEqual(_metadata(pred)[0], "1.5")
                manifest, summary, raw = evaluation_fixture(families)
                manifest["config"]["categorical_encoding"] = encoding
                self.assertEqual(_check(manifest, summary, raw)[0], "1.4")
        pred = prediction_fixture()
        pred["config"]["selection_objective"] = "mae"
        for record in pred["inner_selection"]:
            record["objective"] = "mae"
        self.assertEqual(_metadata(pred)[0], "1.5")

    def test_frozen_grid_no_runtime_import_or_domain_widening(self):
        self.assertNotIn(FAMILY, _DOMAIN_GRID_V1)
        with patch("groupbench.model.candidates_for", side_effect=AssertionError("runtime grid forbidden")):
            self.assertEqual(_metadata(prediction_fixture())[0], "1.5")
            self.assertEqual(_check(*evaluation_fixture())[0], "1.4")

    def test_candidate_and_selection_corruption_rejected_both(self):
        changes = [
            lambda a: a["inner_selection"].pop(),
            lambda a: a["inner_selection"].append(deepcopy(a["inner_selection"][0])),
            lambda a: a["inner_selection"].reverse(),
            lambda a: a["inner_selection"][0].update(candidate="unknown"),
            lambda a: a["inner_selection"][0].update(family="unknown"),
            lambda a: a["inner_selection"][0].update(params={"alpha": True}),
            lambda a: a["inner_selection"][0].update(objective="mse"),
            lambda a: a["inner_selection"][0].update(selection_score=True),
            lambda a: a["inner_selection"][0].update(selection_score=-1),
            lambda a: a["inner_selection"][0].update(selection_score=0.0),
            lambda a: a["inner_selection"][0]["inner_fold_scores"].pop(),
            lambda a: a["inner_selection"][0]["inner_fold_scores"].__setitem__(0, False),
            lambda a: a["inner_selection"][0].update(stale_detail={}),
            lambda a: a["inner_selection"][0]["inner_fit_details"].pop(),
            lambda a: a["inner_selection"][0]["inner_fit_details"][0].update(inner_fold=True),
            lambda a: a["inner_selection"][0]["inner_fit_details"][0].update(unknown=1),
            lambda a: a.update(selected_family="dummy"),
            lambda a: a.update(selected_candidate="group_balanced_ridge_alpha_10"),
            lambda a: a["family_candidates"].update(group_balanced_ridge="group_balanced_ridge_alpha_10"),
            lambda a: a["family_fit_details"][FAMILY].update(alpha=1.0),
            lambda a: a["family_fit_details"].update(dummy={}),
            lambda a: a["family_fit_details"].pop(FAMILY),
            lambda a: a["inner_folds"][0].update(train_group_count=True),
            lambda a: a["inner_folds"][0].update(overlap_count=True),
            lambda a: a["inner_folds"][0].update(test_groups=["a", "a", "a"]),
            lambda a: a["inner_folds"][0].update(domain=None),
            lambda a: a["inner_folds"][0].update(unknown=None),
        ]
        for i, mutate in enumerate(changes):
            with self.subTest(change=i):
                pred = prediction_fixture(); mutate(pred)
                with self.assertRaises(ValueError): _metadata(pred)
                manifest, summary, raw = evaluation_fixture(); mutate(manifest["outer_folds"][0])
                with self.assertRaises(ValueError): _check(manifest, summary, raw)

    def test_recipe_and_weight_field_corruptions(self):
        replacements = {"implementation": "unknown", "training_rows": True, "training_groups": True,
            "transformed_features": True, "alpha": True, "solver": "svd", "tol": True,
            "max_iter": 100, "fit_intercept": 1, "copy_X": 1, "positive": 0, "threads": True,
            "fitting_loss": "group_mae", "weight_rule": "equal_domain", "normalization": "sum_groups",
            "preprocessing_weighting": "weighted", "min_training_group_size": True,
            "max_training_group_size": 100, "min_row_weight": True,
            "max_row_weight": 1.0, "sum_row_weights": 6.0}
        for key, replacement in replacements.items():
            for where in ("inner", "final"):
                with self.subTest(key=key, where=where):
                    pred = prediction_fixture()
                    detail = (pred["family_fit_details"][FAMILY] if where == "final" else
                              pred["inner_selection"][0]["inner_fit_details"][0]["details"])
                    detail[key] = replacement
                    with self.assertRaises(ValueError): _metadata(pred)
        for mutation in (lambda d: d.pop("tol"), lambda d: d.update(weights=[1.0])):
            pred = prediction_fixture(); mutation(pred["family_fit_details"][FAMILY])
            with self.assertRaises(ValueError): _metadata(pred)

    def test_capability_grid_configuration_and_old_version_rejections(self):
        changes = [lambda m: m.update(capabilities=[]), lambda m: m.update(capabilities=[FAMILY + "-v1"] * 2),
            lambda m: m.update(capabilities=[FAMILY + "-v2"]),
            lambda m: m["config"].update(baselines=[FAMILY, FAMILY]),
            lambda m: m["config"].update(baselines=["dummy"]),
            lambda m: m["config"]["candidates"][0].update(params={"alpha": True}),
            lambda m: m["config"]["candidates"].reverse(),
            lambda m: m["config"].update(threads=True),
            lambda m: m["config"].update(inner_splits=True),
            lambda m: m["config"].update(random_state=True),
            lambda m: m["config"].update(inner_strategy="leave_one_domain_out"),
            lambda m: m["config"].update(domain="d"),
            lambda m: m.update(schema_version="9.0")]
        for i, mutate in enumerate(changes):
            with self.subTest(change=i):
                pred = prediction_fixture(); mutate(pred)
                with self.assertRaises(ValueError): _metadata(pred)
                manifest, summary, raw = evaluation_fixture(); mutate(manifest)
                with self.assertRaises(ValueError): _check(manifest, summary, raw)
        for version, protocol in [("1.1", None), ("1.2", "group-fit-predict-distinct-v2"),
                                  ("1.3", "group-fit-predict-extended-families-v1"), ("1.4", "domain-inner-fit-predict-v1")]:
            pred = prediction_fixture(); pred.update(schema_version=version)
            if protocol is None: pred.pop("protocol")
            else: pred["protocol"] = protocol
            # Even stripping config/capabilities leaves explicit stale fit declarations.
            pred.pop("capabilities"); pred["config"].pop("candidates"); pred["config"]["baselines"] = ["dummy"]
            with self.assertRaises(ValueError): _metadata(pred)

    def test_ordinary_records_and_optional_final_alpha_are_strict(self):
        pred = prediction_fixture(("dummy", FAMILY, "nystroem_ridge"))
        for mutate in (lambda p: p["inner_selection"][0].update(params={"strategy": "median"}),
                       lambda p: p["inner_selection"][0].update(inner_fit_details=[]),
                       lambda p: p["family_fit_details"]["nystroem_ridge"].update(alpha=10.0)):
            changed = deepcopy(pred); mutate(changed)
            with self.assertRaises(ValueError): _metadata(changed)
        pred["capabilities"].reverse()
        with self.assertRaises(ValueError): _metadata(pred)

    def test_same_training_slice_has_consistent_preprocessing_and_weights(self):
        for change in (
            lambda p: p["inner_selection"][0]["inner_fit_details"][0]["details"].update(transformed_features=2),
            lambda p: p["family_fit_details"]["group_median"].update(transformed_features=2),
        ):
            pred = prediction_fixture((FAMILY, "group_median")); change(pred)
            with self.assertRaisesRegex(ValueError, "widths differ"): _metadata(pred)
        pred = prediction_fixture()
        # Five rows / three groups could have group sizes (1,1,3) or (1,2,2),
        # but different alphas cannot have different weights on the same slice.
        pred["inner_selection"][0]["inner_fit_details"][0]["details"].update(
            max_training_group_size=3, min_row_weight=5 / 9)
        with self.assertRaisesRegex(ValueError, "summaries differ"): _metadata(pred)

    def test_tie_order_and_final_alpha_follow_declared_family_winner(self):
        pred = prediction_fixture((FAMILY, "dummy"))
        for record in pred["inner_selection"]:
            record["selection_score"] = 0.0
            record["inner_fold_scores"] = [0.0, 0.0]
        self.assertEqual(_metadata(pred)[0], "1.5")
        pred.update(selected_candidate="dummy_mean", selected_family="dummy")
        with self.assertRaises(ValueError): _metadata(pred)
        pred = prediction_fixture()
        pred["inner_selection"][1]["selection_score"] = 0.5
        pred["inner_selection"][1]["inner_fold_scores"] = [0.5, 0.5]
        pred.update(selected_candidate="group_balanced_ridge_alpha_1")
        pred["family_candidates"][FAMILY] = "group_balanced_ridge_alpha_1"
        with self.assertRaises(ValueError): _metadata(pred)
        pred["family_fit_details"][FAMILY]["alpha"] = 1.0
        self.assertEqual(_metadata(pred)[0], "1.5")

    def test_inner_group_extrema_are_bounded_by_the_final_population(self):
        pred = prediction_fixture()
        for record in pred["inner_selection"]:
            # Locally feasible (1,1,3), but a whole-group subset cannot contain
            # size3 when the full population declares maximum size2.
            record["inner_fit_details"][0]["details"].update(
                max_training_group_size=3, min_row_weight=5 / 9)
        with self.assertRaisesRegex(ValueError, "final training population bounds"):
            _metadata(pred)
        pred = prediction_fixture(sizes={"a": 2, "b": 3, "c": 4, "d": 2, "e": 3, "f": 4})
        for record in pred["inner_selection"]:
            # Locally feasible (1,4,4), with unchanged maximum4, but violates
            # the full population's declared minimum size2.
            record["inner_fit_details"][0]["details"].update(
                min_training_group_size=1, max_row_weight=3.0)
        with self.assertRaisesRegex(ValueError, "final training population bounds"):
            _metadata(pred)
        pred = prediction_fixture()
        # Every full-training group occurs in an inner training slice, so an
        # overbroad final maximum also contradicts the complete fold coverage.
        pred["family_fit_details"][FAMILY].update(max_training_group_size=3, min_row_weight=0.5)
        with self.assertRaisesRegex(ValueError, "final training population extrema"):
            _metadata(pred)
        pred = prediction_fixture(sizes={"a": 2, "b": 3, "c": 4, "d": 2, "e": 3, "f": 4})
        pred["family_fit_details"][FAMILY].update(min_training_group_size=1, max_row_weight=3.0)
        with self.assertRaisesRegex(ValueError, "final training population extrema"):
            _metadata(pred)

    def test_v2_real_writer_cannot_omit_same_global_extremum_from_two_inner_fits(self):
        import pandas as pd
        from groupbench import fit_predict

        cases = (
            ([1] + [3] * 8, "min_training_group_size", "max_row_weight", 2),
            ([4] + [2] * 8, "max_training_group_size", "min_row_weight", 3),
        )
        for sizes, field, weight, replacement in cases:
            with self.subTest(field=field):
                groups = [chr(97 + group) for group, size in enumerate(sizes) for _ in range(size)]
                frame = pd.DataFrame({"g": groups, "x": range(len(groups)), "y": range(len(groups))})
                result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                                     baselines=(FAMILY,), inner_splits=3, random_state=0)
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    result.write(root)
                    self.assertEqual(validate_prediction_bundle_schema(root).schema_version, "1.5")
                    manifest = json.loads((root / "manifest.json").read_text())
                    raw = (root / "predictions.csv").read_bytes()
                    full = manifest["family_fit_details"][FAMILY][field]
                    fits = manifest["inner_selection"][0]["inner_fit_details"]
                    contains = [i for i, fit in enumerate(fits) if fit["details"][field] == full]
                    self.assertEqual(len(contains), 2)
                    for record in manifest["inner_selection"]:
                        changed = record["inner_fit_details"][contains[0]]["details"]
                        changed[field] = replacement
                        changed[weight] = changed["training_rows"] / (changed["training_groups"] * replacement)
                    write_bundle(root, manifest, raw=raw)
                    verify_bundle(root)
                    before = {path.name: path.read_bytes() for path in root.iterdir()}
                    with self.assertRaisesRegex(ValueError, "omit the same global group-size extremum"):
                        validate_prediction_bundle_schema(root)
                    self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

    def test_v2_writer_holdout_counts_fit_global_and_required_extrema(self):
        import pandas as pd
        from groupbench import fit_predict

        sizes = (2, 3, 3, 3, 3, 3, 4, 4, 5)
        groups = [chr(97 + index) for index, size in enumerate(sizes) for _ in range(size)]
        frame = pd.DataFrame({"g": groups, "x": range(len(groups)), "y": range(len(groups))})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                             baselines=(FAMILY,), inner_splits=3, objective="group_mae")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result.write(root)
            self.assertEqual(validate_prediction_bundle_schema(root).schema_version, "1.5")
            manifest = json.loads((root / "manifest.json").read_text())
            raw = (root / "predictions.csv").read_bytes()
            self.assertEqual([fold["test_rows"] for fold in manifest["inner_folds"]], [10] * 3)
            for counts in ((5, 10, 15), (8, 8, 14), (9, 10, 11)):
                with self.subTest(counts=counts):
                    candidate = deepcopy(manifest)
                    for index, test_rows in enumerate(counts):
                        train_rows = len(groups) - test_rows
                        candidate["inner_folds"][index].update(train_rows=train_rows, test_rows=test_rows)
                        for record in candidate["inner_selection"]:
                            fit = record["inner_fit_details"][index]
                            fit.update(train_rows=train_rows, test_rows=test_rows)
                            detail = fit["details"]
                            n = detail["training_groups"]
                            detail.update(training_rows=train_rows, sum_row_weights=float(train_rows),
                                          min_row_weight=train_rows / (n * detail["max_training_group_size"]),
                                          max_row_weight=train_rows / (n * detail["min_training_group_size"]))
                    write_bundle(root, candidate, raw=raw)
                    verify_bundle(root)
                    if counts == (9, 10, 11):  # feasible declarations, not independently verified
                        self.assertEqual(validate_prediction_bundle_schema(root).schema_version, "1.5")
                        continue
                    before = {path.name: path.read_bytes() for path in root.iterdir()}
                    with self.assertRaisesRegex(ValueError, "held-out row counts.*group-size extrema"):
                        validate_prediction_bundle_schema(root)
                    self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

    def test_v2_writer_rejects_cross_fold_impossible_ridge_extrema(self):
        import pandas as pd
        from groupbench import fit_predict

        size_by_group = dict(zip("abcdef", (6, 1, 4, 9, 6, 8)))
        labels = [group for group, size in size_by_group.items() for _ in range(size)]
        frame = pd.DataFrame({"g": labels, "x": range(len(labels)), "y": range(len(labels))})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                             baselines=(FAMILY,), inner_splits=3, objective="group_mae")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            result.write(root)
            check = lambda: subprocess.run(
                [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(root)],
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                capture_output=True, text=True, check=False, timeout=30,
            )
            self.assertEqual(check().returncode, 0)
            manifest = json.loads((root / "manifest.json").read_text())
            raw = (root / "predictions.csv").read_bytes()
            extrema_by_holdout = {(1, 9): (2, 9), (4, 8): (1, 7), (6, 6): (1, 9)}
            roster = manifest["inner_folds"]
            self.assertEqual(sorted(f["test_rows"] for f in roster), [10, 12, 12])
            for fold, audit in enumerate(roster):
                held = tuple(sorted(size_by_group[g] for g in audit["test_groups"]))
                a, b = extrema_by_holdout[held]
                rows, groups = audit["train_rows"], audit["train_group_count"]
                for record in manifest["inner_selection"]:
                    record["inner_fit_details"][fold]["details"].update(
                        min_training_group_size=a, max_training_group_size=b,
                        min_row_weight=rows / (groups * b), max_row_weight=rows / (groups * a))
            # The 10-row holdout contains two groups. Its own fit omits
            # global minimum 1, so the held sizes must be 1 + 9. Another
            # fit trains on both these groups but claims a maximum of 7.
            # No individual fit or aggregate global-envelope check spots it.
            write_bundle(root, manifest, raw=raw)
            self.assertEqual(verify_bundle(root).bundle_type, "prediction")
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            with self.assertRaisesRegex(ValueError, "cross-fold group-size extrema"):
                validate_prediction_bundle_schema(root)
            failed = check()
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertEqual(failed.stdout, "")
            self.assertIn("cross-fold group-size extrema", failed.stderr)
            self.assertEqual(before, {path.name: path.read_bytes() for path in root.iterdir()})

    def test_coherent_alternate_prediction_extrema_remain_unverifiable(self):
        pred = prediction_fixture(sizes={"a": 2, "b": 3, "c": 4, "d": 2, "e": 3, "f": 4})
        self.assertEqual(_metadata(pred)[0], "1.5")
        # Each half could instead be (1,4,4), keeping every saved count.
        # Prediction metadata cannot determine which row population was used.
        for record in pred["inner_selection"]:
            for fit in record["inner_fit_details"]:
                fit["details"].update(min_training_group_size=1, max_row_weight=3.0)
        pred["family_fit_details"][FAMILY].update(min_training_group_size=1, max_row_weight=3.0)
        self.assertEqual(_metadata(pred)[0], "1.5")

    def test_evaluation_summary_selected_column_counts_and_seed(self):
        for mutate in (lambda m, s: s.update(protocol="other"),
                       lambda m, s: s.update(capabilities=[]),
                       lambda m, s: m["outer_folds"][0].update(inner_seed=True),
                       lambda m, s: m["outer_folds"][0].update(inner_seed=2),
                       lambda m, s: m["outer_folds"][0].update(unknown=1)):
            manifest, summary, raw = evaluation_fixture(); mutate(manifest, summary)
            with self.assertRaises(ValueError): _check(manifest, summary, raw)
        manifest, summary, raw = evaluation_fixture()
        altered = raw.replace(b"0,a,0,0.0,0.0,0.0", b"0,a,0,0.0,0.0,1.0", 1)
        with self.assertRaisesRegex(ValueError, "selected predictions"): _check(manifest, summary, altered)
        altered = raw.replace(b"prediction_selected", b"prediction_unknown")
        with self.assertRaisesRegex(ValueError, "columns"): _check(manifest, summary, altered)

    def test_rehashed_corruption_fails_and_validators_do_not_write(self):
        for evaluation in (False, True):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name)
                manifest, summary, raw = evaluation_fixture() if evaluation else (prediction_fixture(), None, b"row_position,prediction\n0,0.0\n1,0.0\n")
                write_bundle(root, manifest, summary, raw)
                validate = validate_evaluation_bundle if evaluation else validate_prediction_bundle_schema
                before = {p.name: p.read_bytes() for p in root.iterdir()}
                checked = validate(root)
                self.assertEqual(checked.schema_version, "1.4" if evaluation else "1.5")
                self.assertIn("extended_family_declarations", checked.checked_scope)
                self.assertIn("weight_execution", checked.unchecked_metadata)
                self.assertIn("actual_inner_predictions_and_score_computation", checked.unchecked_metadata)
                self.assertNotIn("inner_selection", checked.unchecked_metadata)
                self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
                target = manifest["outer_folds"][0] if evaluation else manifest
                target["family_fit_details"][FAMILY]["normalization"] = "sum_groups"
                write_bundle(root, manifest, summary, raw)
                verify_bundle(root)
                with self.assertRaises(ValueError): validate(root)


if __name__ == "__main__":
    unittest.main()
