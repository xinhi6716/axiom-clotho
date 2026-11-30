"""Original synthetic saved-bundle fixtures; no network, raw datasets or models."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from groupbench import validate_prediction_bundle_schema
from groupbench.prediction_schema import MAX_MANIFEST_BYTES, MAX_PREDICTION_CSV_BYTES
from groupbench.verification import verify_bundle


def manifest(version="1.1"):
    value = {
        "schema_version": version, "mode": "fit_predict", "n_training_rows": 4,
        "n_training_groups": 2, "n_predictions": 2,
        "feature_schema": [{"name": "voltage", "dtype": "float64"}],
        "config": {"features": ["voltage"]},
    }
    if version != "1.0":
        value["input_support"] = {
            "schema_version": "1.0", "reference": "full_training_features_before_imputation",
            "action": "diagnostic_only_no_input_changes", "n_training_rows": 4,
            "n_prediction_rows": 2, "rows_with_any_flag": 1,
            "row_flag_counts": {"missing_value": 0, "numeric_outside_training_range": 1,
                                "unseen_category": 0, "non_missing_value_in_all_missing_training_feature": 0},
            "features": [{"name": "voltage", "kind": "numeric", "training_missing_count": 0,
                          "training_support": "observed_non_missing_values", "prediction_missing_count": 0,
                          "prediction_non_missing_without_training_values_count": 0,
                          "below_training_min_count": 1, "above_training_max_count": 0}],
        }
    if version == "1.2":
        value["protocol"] = "group-fit-predict-distinct-v2"
        value["config"]["categorical_encoding"] = "distinct-v2"
    return value


def write_bundle(directory, value=None, csv=b"row_position,prediction\n0,1.5\n1,-2e-3\n", raw=None):
    raw = raw if raw is not None else json.dumps(manifest() if value is None else value).encode()
    payloads = {"manifest.json": raw, "predictions.csv": csv}
    for name, data in payloads.items():
        (directory / name).write_bytes(data)
    (directory / "checksums.json").write_text(json.dumps({"algorithm": "sha256", "files": {
        name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}}))


class PredictionSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "run"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, value=None, **kwargs):
        write_bundle(self.root, value, **kwargs)
        return validate_prediction_bundle_schema(self.root)

    def reject(self, value=None, **kwargs):
        write_bundle(self.root, value, **kwargs)
        # Byte integrity can succeed even when this explicit metadata check fails.
        verify_bundle(self.root)
        with self.assertRaises(ValueError):
            validate_prediction_bundle_schema(self.root)

    def test_three_supported_versions_and_read_only(self):
        for version in ("1.0", "1.1", "1.2"):
            with self.subTest(version=version):
                write_bundle(self.root, manifest(version))
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                result = validate_prediction_bundle_schema(self.root)
                self.assertEqual(result.schema_version, version)
                self.assertEqual(result.n_predictions, 2)
                self.assertEqual(result.n_features, 1)
                self.assertEqual(result.input_support == "unavailable", version == "1.0")
                self.assertIn("not_validated", result.unchecked_metadata)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_explicit_selected_dummy_mean_requires_constant_predictions(self):
        import pandas as pd
        from groupbench import fit_predict

        train = pd.DataFrame({"g": list("abcd") * 2, "x": range(8), "y": range(8)})
        query = pd.DataFrame({"x": [3, 5]})
        fit_predict(train, query, target="y", group="g", baselines=("dummy",),
                    inner_splits=2).write(self.root, overwrite=True)
        value = json.loads((self.root / "manifest.json").read_text())
        self.assertEqual((value["selected_candidate"], value["selected_family"]), ("dummy_mean", "dummy"))
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        for csv in (b"row_position,prediction\n0,3.5\n1,4.5\n",
                    b"row_position,prediction\n0,9007199254740992\n1,9007199254740993\n"):
            write_bundle(self.root, value, csv=csv)
            self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
            before = {p.name: p.read_bytes() for p in self.root.iterdir()}
            with self.assertRaisesRegex(ValueError, "Dummy mean predictions must broadcast"):
                validate_prediction_bundle_schema(self.root)
            self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        # The training mean itself is not retained. Optional historical
        # omissions do not establish which refit generated the predictions.
        write_bundle(self.root, value, csv=b"row_position,prediction\n0,-0.0\n1,0e-400\n")
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        value.pop("selected_candidate")
        write_bundle(self.root, value)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)

    def test_actual_writer_validates_declared_input_digest_roles(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("aabbcc"), "x": range(6), "y": range(6)})
        run = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                          baselines=("dummy",), inner_splits=2,
                          source_sha256="AA" * 32, prediction_source_sha256="bB" * 32)
        run.write(self.root, overwrite=True)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        raw = (self.root / "predictions.csv").read_bytes()
        original = json.loads((self.root / "manifest.json").read_text())

        cases = {
            "training_data_sha256": (None, "A" * 64, "0" * 63),
            "new_features_sha256": (None, "Z" * 64, "0" * 63),
            "source_file_sha256": (17, "x" * 64, "A" * 64 + " "),
            "prediction_source_file_sha256": (True, "x" * 64, "A" * 64 + " "),
        }
        for field, variants in cases.items():
            for malformed in variants:
                with self.subTest(field=field, malformed=malformed):
                    write_bundle(self.root, original | {field: malformed}, csv=raw)
                    self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                    before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                    with self.assertRaisesRegex(ValueError, field):
                        validate_prediction_bundle_schema(self.root)
                    self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
        # These are declarations, not proofs. Source hashes are optional
        # caller input and an absent historical field is not a fake digest.
        write_bundle(self.root, original | {"source_file_sha256": None,
                                           "prediction_source_file_sha256": None}, csv=raw)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        write_bundle(self.root, {k: v for k, v in original.items() if k not in cases}, csv=raw)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)

    def test_real_writer_groups_cannot_be_replaced_with_lone_surrogates(self):
        import pandas as pd
        from groupbench import fit_predict

        names = ["a", "b", "c", "d", "e", "𠮷"]
        frame = pd.DataFrame({"g": names * 2, "d": ["A", "A", "B", "B", "C", "C"] * 2,
                              "x": range(12), "y": range(12)})
        cases = (("1.1", ("dummy",), {}),
                 ("1.2", ("dummy",), {"categorical_encoding": "distinct-v2"}),
                 ("1.3", ("group_median",), {}),
                 ("1.4", ("dummy",), {"domain": "d", "inner_strategy": "leave_one_domain_out", "inner_splits": None}),
                 ("1.5", ("group_balanced_ridge",), {}))
        for version, families, options in cases:
            with self.subTest(version=version):
                opts = {"target": "y", "group": "g", "features": ["x"], "baselines": families}
                if version != "1.4":
                    opts["inner_splits"] = 2
                result = fit_predict(frame, frame[["x"]].head(2), **(opts | options))
                result.write(self.root, overwrite=True)
                self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)
                raw = (self.root / "predictions.csv").read_bytes()
                manifest = json.loads((self.root / "manifest.json").read_text())
                invalid = "\ud800"
                for fold in manifest["inner_folds"]:
                    for field in ("train_groups", "test_groups"):
                        fold[field] = sorted(invalid if group == names[-1] else group for group in fold[field])
                if version == "1.4":
                    domains = manifest["config"]["group_domains"]
                    domains[invalid] = domains.pop(names[-1])
                write_bundle(self.root, manifest, csv=raw)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "group identities|group partition|mapping identity"):
                    validate_prediction_bundle_schema(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_domain_writer_and_reader_require_unicode_scalar_labels(self):
        from groupbench import fit_predict
        from test_domain_inner import fixture, ARGS

        frame = fixture()
        frame["d"] = frame["d"].replace({"C": "𠮷"})
        result = fit_predict(frame, frame[["x"]].head(2), **ARGS)
        result.write(self.root)
        self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, "1.4")
        raw = (self.root / "predictions.csv").read_bytes()
        manifest = json.loads((self.root / "manifest.json").read_text())
        replacement = "\ud800"
        mapping = manifest["config"]["group_domains"]
        for group in ("e", "f"):
            mapping[group] = replacement
        for fold in manifest["inner_folds"]:
            for field in ("train_domains", "test_domains"):
                fold[field] = [replacement if label == "𠮷" else label for label in fold[field]]
        write_bundle(self.root, manifest, csv=raw)
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        with self.assertRaisesRegex(ValueError, "domain mapping identity"):
            validate_prediction_bundle_schema(self.root)

    def test_ordinary_writer_requires_selected_winner_and_weighted_scores(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": ["a", "a", "a", "b", "b", "c", "d", "e", "f"],
                              "x": range(9), "y": [i * i for i in range(9)]})
        for encoding, version in (("legacy-v1", "1.1"), ("distinct-v2", "1.2")):
            for objective in ("mae", "group_mae"):
                with self.subTest(version=version, objective=objective):
                    run = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                                      baselines=("ridge",), inner_splits=2, objective=objective,
                                      categorical_encoding=encoding)
                    run.write(self.root, overwrite=True)
                    self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)
                    raw = (self.root / "predictions.csv").read_bytes()
                    manifest = json.loads((self.root / "manifest.json").read_text())
                    for mode in ("winner", "pool"):
                        with self.subTest(mode=mode):
                            changed = copy.deepcopy(manifest)
                            wrong = max(changed["inner_selection"], key=lambda record: record["selection_score"])
                            self.assertGreater(wrong["selection_score"],
                                               min(r["selection_score"] for r in changed["inner_selection"]))
                            if mode == "winner":
                                changed["selected_candidate"] = wrong["candidate"]
                            else:
                                wrong["selection_score"] *= 2
                            write_bundle(self.root, changed, csv=raw)
                            self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                            before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                            with self.assertRaisesRegex(ValueError, "selected ordinary candidate|pooled ordinary inner"):
                                validate_prediction_bundle_schema(self.root)
                            self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})
                            changed.pop("inner_selection")
                            write_bundle(self.root, changed, csv=raw)
                            self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)

    def test_unknown_metadata_is_explicitly_not_validated_or_followed(self):
        value = manifest()
        value.update(private_source_path="/never/open/this", future_metadata={"opaque": [1, "label"]})
        value["feature_schema"][0]["dtype"] = "arbitrary label not inferred"
        self.assertEqual(self.check(value).n_predictions, 2)

    def test_unsupported_modes_versions_protocols_and_binary(self):
        variants = [dict(mode="benchmark"), dict(schema_version="2.0"), dict(schema_version=True),
                    dict(schema_id="groupbench-binary-prediction"), dict(protocol="unknown")]
        for update in variants:
            with self.subTest(update=update):
                value = manifest(); value.update(update); self.reject(value)
        value = manifest("1.2"); del value["protocol"]; self.reject(value)
        value = manifest("1.2"); value["config"]["categorical_encoding"] = "legacy-v1"; self.reject(value)
        value = manifest(); value["config"]["categorical_encoding"] = "distinct-v2"; self.reject(value)

    def test_old_support_unavailable_not_zero_or_silently_upgraded(self):
        value = manifest("1.0")
        self.assertEqual(self.check(value).input_support, "unavailable")
        value["input_support"] = manifest()["input_support"]; self.reject(value)
        value = manifest(); del value["input_support"]; self.reject(value)

    def test_cli_binds_support_kind_to_retained_feature_dtype(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": ["a", "a", "b", "b", "c", "c"],
                              "voltage": [1., 2., 3., 4., 5., 6.],
                              "material": ["a", "b"] * 3, "y": range(6)})
        incoming = pd.DataFrame({"voltage": [2., 3.], "material": ["a", "b"]})
        result = fit_predict(frame, incoming, target="y", group="g", baselines=("dummy",),
                             inner_splits=2)
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

        def replay():
            return subprocess.run(command, env=env, text=True, capture_output=True, timeout=30)

        result.write(self.root, overwrite=True)
        self.assertEqual(replay().returncode, 0)
        csv = (self.root / "predictions.csv").read_bytes()
        for index, wrong_dtype in ((0, "object"), (1, "float64")):
            with self.subTest(dtype=wrong_dtype):
                altered = copy.deepcopy(result.manifest)
                altered["feature_schema"][index]["dtype"] = wrong_dtype
                write_bundle(self.root, altered, csv=csv)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("support kind differs from the retained feature dtype", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Preserve the narrow schema check for unfamiliar historical dtypes.
        legacy = copy.deepcopy(result.manifest)
        legacy["feature_schema"][0]["dtype"] = "historical numeric type"
        write_bundle(self.root, legacy, csv=csv)
        self.assertEqual(replay().returncode, 0)

    def test_cli_reconciles_retained_package_source_map_digest(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abc") * 2, "x": range(6), "y": range(6)})
        fit = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                          baselines=("dummy",), inner_splits=2)
        fit.write(self.root)
        observed = fit.manifest["package_source"]
        self.assertEqual(observed["status"], "available")
        raw = (self.root / "predictions.csv").read_bytes()
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        altered = copy.deepcopy(fit.manifest)
        files = altered["package_source"]["files"]
        name = next(iter(files))
        files[name] = ("1" if files[name][0] == "0" else "0") + files[name][1:]
        write_bundle(self.root, altered, csv=raw)
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("source-map aggregate digest", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # A coherent map may be historical; validation only checks declaration
        # consistency and does not inspect the currently installed source files.
        body = {key: value for key, value in altered["package_source"].items()
                if key not in ("status", "sha256")}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        altered["package_source"]["sha256"] = hashlib.sha256(canonical).hexdigest()
        write_bundle(self.root, altered, csv=raw)
        self.assertEqual(replay().returncode, 0)

    def test_cli_rejects_nonzero_prediction_collapsing_to_zero(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abc") * 2, "x": range(6), "y": [0.] * 6})
        fit = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                          baselines=("dummy",), inner_splits=2)
        fit.write(self.root)
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)

        def publish(token):
            write_bundle(self.root, fit.manifest,
                         csv=f"row_position,prediction\n0,{token}\n1,{token}\n".encode())
            self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")

        for token in ("-0e-999", "5e-324", "-5e-324"):
            with self.subTest(token=token):
                publish(token)
                self.assertEqual(replay().returncode, 0)
        for token in ("1e-4000", "-2e-324"):
            with self.subTest(token=token):
                publish(token)
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("prediction underflows to zero", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_binds_v13_optional_preprocessing_to_shared_training_slice(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "x": range(18),
                              "material": list("aab") * 6, "y": range(18)})
        fit = fit_predict(frame, frame[["x", "material"]].head(2), target="y", group="g",
                          baselines=("group_median", "nystroem_ridge"), inner_splits=3)
        fit.write(self.root)
        self.assertEqual(fit.manifest["schema_version"], "1.3")
        raw = (self.root / "predictions.csv").read_bytes()
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        for stage in ("inner", "final"):
            with self.subTest(stage=stage):
                altered = copy.deepcopy(fit.manifest)
                if stage == "inner":
                    candidate = next(r for r in altered["inner_selection"] if r["family"] == "group_median")
                    details = candidate["inner_fit_details"][0]["details"]
                else:
                    details = altered["family_fit_details"]["group_median"]
                details["transformed_features"] += 1
                write_bundle(self.root, altered, csv=raw)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("preprocessing widths differ", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_v1_optional_prediction_width_requires_feasible_feature_roster(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "x": range(18),
                              "d": list("AAABBB") * 3, "y": range(18)})
        for version, kwargs in (
            ("1.3", {"inner_splits": 3}),
            ("1.4", {"inner_splits": None, "domain": "d", "inner_strategy": "leave_one_domain_out"}),
        ):
            with self.subTest(version=version):
                fit = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                                  features=("x",), baselines=("group_median",), **kwargs)
                fit.write(self.root, overwrite=True)
                self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)
                raw = (self.root / "predictions.csv").read_bytes()
                for stage in ("inner", "final"):
                    with self.subTest(stage=stage):
                        modified = copy.deepcopy(fit.manifest)
                        if stage == "inner":
                            details = modified["inner_selection"][0]["inner_fit_details"][0]["details"]
                        else:
                            details = modified["family_fit_details"]["group_median"]
                        self.assertEqual(details["transformed_features"], 1)
                        details["transformed_features"] = 2
                        write_bundle(self.root, modified, csv=raw)
                        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                        with self.assertRaisesRegex(ValueError, "preprocessing width is impossible"):
                            validate_prediction_bundle_schema(self.root)
                        # A genuinely opaque historical label is not enough
                        # evidence to infer this old receipt's transform.
                        modified["feature_schema"][0]["dtype"] = "historical_float"
                        write_bundle(self.root, modified, csv=raw)
                        self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)

    def test_cli_validates_ordinary_prediction_inner_receipts(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "voltage": range(18), "y": range(18)})
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        cmd = [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)

        for encoding, version in (("legacy-v1", "1.1"), ("distinct-v2", "1.2")):
            with self.subTest(version=version):
                fit = fit_predict(frame, frame[["voltage"]].head(2), target="y", group="g",
                                  baselines=("dummy",), inner_splits=3, categorical_encoding=encoding)
                fit.write(self.root, overwrite=True)
                self.assertEqual(fit.manifest["schema_version"], version)
                raw = (self.root / "predictions.csv").read_bytes()
                self.assertEqual(replay().returncode, 0)

                for change in ("rows", "group_ids"):
                    with self.subTest(change=change):
                        altered = copy.deepcopy(fit.manifest)
                        first, second, _ = altered["inner_folds"]
                        if change == "rows":
                            first["test_rows"] -= 1
                            first["train_rows"] += 1
                        else:
                            for key in ("train_groups", "test_groups"):
                                second[key] = first[key][:]
                        write_bundle(self.root, altered, csv=raw)
                        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                        reply = replay()
                        self.assertEqual(reply.returncode, 2, reply.stderr)
                        self.assertIn("prediction inner", reply.stderr)
                        self.assertFalse(reply.stdout)
                        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

                legacy = copy.deepcopy(fit.manifest)
                legacy.pop("inner_folds")
                write_bundle(self.root, legacy, csv=raw)
                self.assertEqual(replay().returncode, 0)

    def test_greedy_prediction_receipts_reject_impossible_held_loads(self):
        import pandas as pd
        from groupbench import fit_predict

        labels = list("abbccccddddd")
        frame = pd.DataFrame({"g": labels, "x": range(12), "y": [0] * 12,
                              "d": ["early" if g in "ab" else "late" for g in labels]})
        cases = (("1.1", ("dummy",), {}),
                 ("1.2", ("dummy",), {"categorical_encoding": "distinct-v2"}),
                 ("1.3", ("group_median",), {}),
                 ("1.5", ("group_balanced_ridge",), {}))
        for version, baselines, options in cases:
            with self.subTest(version=version):
                fit = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                                  features=["x"], baselines=baselines, inner_splits=2, **options)
                fit.write(self.root, overwrite=True)
                self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, version)
                under_test = copy.deepcopy(fit.manifest)
                raw = (self.root / "predictions.csv").read_bytes()
                for fold, (held, trained, small, large) in enumerate(
                        (("ab", "cd", 4, 5), ("cd", "ab", 1, 2))):
                    train, test = small + large, 12 - small - large
                    under_test["inner_folds"][fold].update(
                        train_groups=list(trained), test_groups=list(held),
                        train_rows=train, test_rows=test, train_group_count=2, test_group_count=2)
                    for receipt in under_test["inner_selection"]:
                        if "inner_fit_details" not in receipt:
                            continue
                        item = receipt["inner_fit_details"][fold]
                        item.update(train_rows=train, test_rows=test)
                        item["details"]["training_rows"] = train
                        if version == "1.5":
                            item["details"].update(
                                min_training_group_size=small, max_training_group_size=large,
                                min_row_weight=train / (2 * large),
                                max_row_weight=train / (2 * small), sum_row_weights=float(train))
                # Totals, rosters, weighted zero errors and per-fit totals
                # agree, but no largest-first grouped splitter can hold
                # out 9 rows in two groups while another fold has 3 rows.
                under_test["environment"]["numpy"] = "historical-backend"
                write_bundle(self.root, under_test, csv=raw)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                with self.assertRaisesRegex(ValueError, "held-out loads are impossible"):
                    validate_prediction_bundle_schema(self.root)
                if version == "1.3":
                    before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                    result = subprocess.run(
                        [sys.executable, "-m", "groupbench", "validate-prediction-bundle", str(self.root)],
                        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                        capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("held-out loads are impossible", result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

        # Domain-held-out folds intentionally use those same unbalanced
        # group partitions; this is valid and not a GroupKFold receipt.
        fit = fit_predict(frame, frame[["x"]].head(2), target="y", group="g", features=["x"],
                          baselines=("group_median",), inner_splits=None, domain="d",
                          inner_strategy="leave_one_domain_out")
        fit.write(self.root, overwrite=True)
        self.assertEqual([f["test_rows"] for f in fit.manifest["inner_folds"]], [3, 9])
        self.assertEqual(validate_prediction_bundle_schema(self.root).schema_version, "1.4")

    def test_count_types_and_bounds(self):
        for key in ("n_training_rows", "n_training_groups", "n_predictions"):
            for bad in (True, False, 0, -1, 1.0, "2", None, 20001):
                with self.subTest(key=key, bad=bad):
                    value = manifest(); value[key] = bad; self.reject(value)
        value = manifest(); value["n_training_groups"] = 5; self.reject(value)

    def test_feature_schema_and_order(self):
        for bad in (None, [], {}, [None], [{"name": "", "dtype": "int64"}],
                    [{"name": "voltage", "dtype": ""}], [{"name": "v\0", "dtype": "float"}],
                    [{"name": "voltage", "dtype": "float"}] * 2,
                    [{"name": str(i), "dtype": "float"} for i in range(101)]):
            with self.subTest(bad=str(bad)[:50]):
                value = manifest(); value["feature_schema"] = bad; self.reject(value)
        value = manifest(); value["config"]["features"] = ["other"]; self.reject(value)

    def test_csv_structure_and_positions(self):
        for text in ("", "prediction,row_position\n1,0\n2,1\n", "row_position,prediction,prediction\n0,1,1\n",
                     "row_position,prediction\n0,1\n", "row_position,prediction\n0,1\n1,2\n2,3\n",
                     "row_position,prediction\n0,1\n0,2\n", "row_position,prediction\n1,1\n0,2\n",
                     "row_position,prediction\n0,1\n\n1,2\n", "row_position,prediction\n0,1,extra\n1,2\n"):
            with self.subTest(text=text): self.reject(csv=text.encode())
        for pos in ("00", "+0", "0.0", " 0", "-0", "０"):
            self.reject(csv=f"row_position,prediction\n{pos},1\n1,2\n".encode())

    def test_real_writer_bare_integer_replay_matches_saved_scoring(self):
        import pandas as pd
        from groupbench import fit_predict
        from groupbench.saved_scoring import SavedScoringError, score_saved_predictions

        frame = pd.DataFrame({"g": list("abcdef") * 2, "x": range(12), "y": range(12)})
        run = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                          baselines=("ridge",), inner_splits=2)
        run.write(self.root, overwrite=True)
        saved = json.loads((self.root / "manifest.json").read_text())
        outcomes = self.root.parent / "outcomes.csv"
        outcomes.write_text("row_position,group,observed\n0,A,1\n1,B,1\n")
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        score_saved_predictions(self.root, outcomes)

        for token in ("+9007199254740993", "-9007199254740993"):
            with self.subTest(token=token):
                write_bundle(self.root, saved, csv=f"row_position,prediction\n0,{token}\n1,2\n".encode())
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                with self.assertRaises(SavedScoringError):
                    score_saved_predictions(self.root, outcomes)
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "integer.*exactly representable"):
                    validate_prediction_bundle_schema(self.root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Exactly representable large integers are accepted; explicitly
        # decimal/scientific syntax keeps documented binary64 rounding.
        for token in ("9007199254740992", "-9007199254740992", "9007199254740993.0", "9.007199254740993e15"):
            write_bundle(self.root, saved, csv=f"row_position,prediction\n0,{token}\n1,2\n".encode())
            self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
            score_saved_predictions(self.root, outcomes)

    def test_prediction_numbers_strict_and_finite(self):
        for token in ("", "NaN", "Infinity", "-inf", "1e309", "1_0", "0x10", "true", " 1", "１", "1" * 65):
            with self.subTest(token=token): self.reject(csv=f"row_position,prediction\n0,{token}\n1,2\n".encode())
        self.check(csv=b'row_position,prediction\r\n0,"+1.0e-9"\r\n1,-0\r\n')

    def test_invalid_encoding_and_nul(self):
        for bad in (b"\xff", b"row_position,prediction\n0,1\x00\n1,2\n", b'row_position,prediction\n0,"1\n1,2\n'):
            self.reject(csv=bad)
        self.reject(raw=b"\xff")

    def test_strict_global_json_even_in_unchecked_metadata(self):
        valid = json.dumps(manifest())
        for suffix in ('"extra":NaN', '"extra":Infinity', '"extra":1e999', '"extra":' + '1'*101,
                       '"extra":1,"extra":2'):
            self.reject(raw=(valid[:-1] + ',' + suffix + '}').encode())
        self.reject(raw=b'[]')
        self.reject(raw=(valid[:-1] + ',"config":{}}').encode())
        self.reject(raw=b'['*1100 + b'0' + b']'*1100)

    def test_support_constants_bounds_and_boolean(self):
        for key, bad in (("schema_version", "2.0"), ("reference", "new_rows"), ("action", "filter"),
                         ("n_training_rows", 3), ("n_prediction_rows", 1), ("rows_with_any_flag", True)):
            value = manifest(); value["input_support"][key] = bad; self.reject(value)
        value = manifest(); value["input_support"]["row_flag_counts"]["new_flag"] = 0; self.reject(value)
        value = manifest(); value["input_support"]["row_flag_counts"]["missing_value"] = True; self.reject(value)

    def test_support_union_inequalities_not_sum_assumption(self):
        value = manifest(); support = value["input_support"]
        support["rows_with_any_flag"] = 0; self.reject(value)
        value = manifest(); value["input_support"]["row_flag_counts"]["numeric_outside_training_range"] = 2; self.reject(value)
        # Overlap between flags is permitted; union need not be their sum.
        value = manifest(); support = value["input_support"]
        other = {"name": "category", "dtype": "object"}
        value["feature_schema"].append(other); value["config"]["features"].append("category")
        support["features"].append({"name": "category", "kind": "categorical", "training_missing_count": 0,
             "training_support": "observed_non_missing_values", "prediction_missing_count": 0,
             "prediction_non_missing_without_training_values_count": 0, "unseen_category_count": 1})
        support["row_flag_counts"]["unseen_category"] = 1
        self.check(value)  # both flags on one row remains possible

    def test_categorical_unsupported_union_cannot_exceed_unseen_union(self):
        value = manifest()
        names = ["left", "right"]
        value["feature_schema"] = [{"name": name, "dtype": "object"} for name in names]
        value["config"]["features"] = names
        support = value["input_support"]
        support["rows_with_any_flag"] = 2
        flags = support["row_flag_counts"]
        flags.update(missing_value=2, numeric_outside_training_range=0, unseen_category=1,
                     non_missing_value_in_all_missing_training_feature=2)
        support["features"] = [
            {"name": name, "kind": "categorical", "training_missing_count": 4,
             "training_support": "unavailable_all_missing", "prediction_missing_count": 1,
             "prediction_non_missing_without_training_values_count": 1, "unseen_category_count": 1}
            for name in names
        ]
        self.reject(value)
        flags["unseen_category"] = 2
        self.check(value)
        # A numeric unsupported row need not be unseen categorically.
        flags["unseen_category"] = 1
        item = support["features"][0]
        item.pop("unseen_category_count")
        item.update(kind="numeric", below_training_min_count=None, above_training_max_count=None)
        value["feature_schema"][0]["dtype"] = "float64"
        self.check(value)

    def test_unseen_flags_cannot_exceed_categories_implied_by_training_support(self):
        import pandas as pd
        from groupbench import fit_predict
        training = pd.DataFrame({"g": ["a", "b", "c", "d"], "y": [1, 2, 3, 4],
                                 "a": pd.Series([None] * 4, dtype=object),
                                 "b": pd.Series([None] * 4, dtype=object)})
        query = pd.DataFrame({"a": ["new", None], "b": [None, "new"]})
        result = fit_predict(training, query, target="y", group="g", baselines=("dummy",), inner_splits=2)
        result.write(self.root, overwrite=True)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        value = json.loads((self.root / "manifest.json").read_text())
        flags = value["input_support"]["row_flag_counts"]
        self.assertEqual(flags["unseen_category"], 2)
        self.assertEqual(flags["non_missing_value_in_all_missing_training_feature"], 2)
        csv = (self.root / "predictions.csv").read_bytes()
        flags["non_missing_value_in_all_missing_training_feature"] = 1
        write_bundle(self.root, value, csv=csv)
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        with self.assertRaisesRegex(ValueError, "aggregate unseen count exceeds"):
            validate_prediction_bundle_schema(self.root)

        # A genuine unseen category on a feature with observed training
        # values can supply the difference without unsupported rows.
        training["b"] = ["known"] * 4
        fit_predict(training, query, target="y", group="g", baselines=("dummy",),
                    inner_splits=2).write(self.root, overwrite=True)
        accepted = json.loads((self.root / "manifest.json").read_text())["input_support"]["row_flag_counts"]
        self.assertEqual(accepted["unseen_category"], 2)
        self.assertEqual(accepted["non_missing_value_in_all_missing_training_feature"], 1)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)

    def test_all_missing_complements_reconcile_aggregate_counts_in_real_bundle(self):
        import pandas as pd
        from groupbench import fit_predict

        training = pd.DataFrame({"g": ["a", "b", "c", "d"], "y": [1, 2, 3, 4],
                                 "a": pd.Series([None] * 4, dtype=object),
                                 "b": pd.Series([None] * 4, dtype=object)})
        query = pd.DataFrame({"a": ["new", None], "b": [None, "new"]})
        fit_predict(training, query, target="y", group="g", baselines=("dummy",),
                    inner_splits=2).write(self.root, overwrite=True)
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)
        value = json.loads((self.root / "manifest.json").read_text())
        csv = (self.root / "predictions.csv").read_bytes()
        actual = value["input_support"]["row_flag_counts"]
        self.assertEqual((actual["missing_value"], actual["unseen_category"],
                          actual["non_missing_value_in_all_missing_training_feature"]), (2, 2, 2))
        for changed in ({"unseen_category": 1, "non_missing_value_in_all_missing_training_feature": 1},
                        {"missing_value": 1}):
            with self.subTest(changed=changed):
                impossible = copy.deepcopy(value)
                impossible["input_support"]["row_flag_counts"].update(changed)
                write_bundle(self.root, impossible, csv=csv)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                with self.assertRaisesRegex(ValueError, "contradict all-missing feature complements"):
                    validate_prediction_bundle_schema(self.root)

        # The two all-missing features may have identical missing sets;
        # a separate supported feature then supplies missingness on the
        # other query row without enlarging their unsupported union.
        training["c"] = ["known"] * 4
        query["b"] = query["a"]
        query["c"] = [None, "known"]
        fit_predict(training, query, target="y", group="g", baselines=("dummy",),
                    inner_splits=2).write(self.root, overwrite=True)
        actual = json.loads((self.root / "manifest.json").read_text())["input_support"]["row_flag_counts"]
        self.assertEqual((actual["missing_value"], actual["unseen_category"],
                          actual["non_missing_value_in_all_missing_training_feature"]), (2, 1, 1))
        self.assertEqual(validate_prediction_bundle_schema(self.root).n_predictions, 2)

    def test_support_missingness_constraints(self):
        for update in ({"training_missing_count": 4}, {"prediction_missing_count": 2},
                       {"prediction_non_missing_without_training_values_count": 1},
                       {"below_training_min_count": None}, {"above_training_max_count": 2},
                       {"unseen_category_count": 0}, {"name": "wrong"}, {"kind": "unknown"}):
            value = manifest(); value["input_support"]["features"][0].update(update); self.reject(value)

    def test_all_missing_numeric_and_categorical(self):
        for kind in ("numeric", "categorical"):
            value = manifest(); support = value["input_support"]; item = support["features"][0]
            item.update(kind=kind, training_missing_count=4, training_support="unavailable_all_missing",
                        prediction_missing_count=1, prediction_non_missing_without_training_values_count=1)
            support["rows_with_any_flag"] = 2
            support["row_flag_counts"].update(missing_value=1, numeric_outside_training_range=0,
                        non_missing_value_in_all_missing_training_feature=1)
            if kind == "numeric":
                item.update(below_training_min_count=None, above_training_max_count=None)
            else:
                value["feature_schema"][0]["dtype"] = "object"
                del item["below_training_min_count"]; del item["above_training_max_count"]
                item["unseen_category_count"] = 1; support["row_flag_counts"]["unseen_category"] = 1
            self.check(value)
            item["prediction_non_missing_without_training_values_count"] = 0; self.reject(value)

    def test_per_feature_disjoint_flags_bound_overall_union(self):
        value = manifest(); support = value["input_support"]; item = support["features"][0]
        item["prediction_missing_count"] = 1
        support["row_flag_counts"]["missing_value"] = 1
        self.reject(value)  # missing1 + outside1 requires two distinct rows
        support["rows_with_any_flag"] = 2; self.check(value)
        for kind in ("numeric", "categorical"):
            value = manifest(); support = value["input_support"]; item = support["features"][0]
            item.update(kind=kind, training_missing_count=4, training_support="unavailable_all_missing",
                        prediction_missing_count=1, prediction_non_missing_without_training_values_count=1)
            support["row_flag_counts"].update(missing_value=1, numeric_outside_training_range=0,
                                             non_missing_value_in_all_missing_training_feature=1)
            if kind == "numeric":
                item.update(below_training_min_count=None, above_training_max_count=None)
            else:
                value["feature_schema"][0]["dtype"] = "object"
                del item["below_training_min_count"]; del item["above_training_max_count"]
                item["unseen_category_count"] = 1; support["row_flag_counts"]["unseen_category"] = 1
            self.reject(value)  # all rows missing or unsupported, union cannot be one
            support["rows_with_any_flag"] = 2; self.check(value)

    def test_hash_mismatch_evaluation_and_stale_report(self):
        write_bundle(self.root)
        (self.root / "predictions.csv").write_bytes(b"tampered")
        with self.assertRaises(ValueError): validate_prediction_bundle_schema(self.root)
        write_bundle(self.root)
        (self.root / "report.html").write_text("do not render")
        with self.assertRaises(ValueError): validate_prediction_bundle_schema(self.root)
        (self.root / "report.html").unlink()
        records = json.loads((self.root / "checksums.json").read_text())
        records["files"].update({"report.html": "0" * 64, "summary.json": "0" * 64})
        (self.root / "checksums.json").write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "evaluation"): validate_prediction_bundle_schema(self.root)

    def test_parser_caps_and_unchanged_byte_verify(self):
        value = manifest(); value["opaque"] = "x" * MAX_MANIFEST_BYTES
        self.reject(value)
        self.reject(csv=b" " * (MAX_PREDICTION_CSV_BYTES + 1))

    def test_exact_public_row_feature_and_manifest_limits(self):
        value = manifest("1.0")
        value.update(n_training_rows=20000, n_training_groups=20000, n_predictions=20000)
        value["feature_schema"] = [{"name": f"x{i}", "dtype": "float64"} for i in range(100)]
        value["config"]["features"] = [f"x{i}" for i in range(100)]
        raw_csv = ("row_position,prediction\n" + "".join(f"{i},1.0\n" for i in range(20000))).encode()
        self.assertEqual(self.check(value, csv=raw_csv).n_predictions, 20000)
        value = manifest("1.0"); value["opaque"] = ""
        empty = json.dumps(value).encode()
        value["opaque"] = "x" * (MAX_MANIFEST_BYTES - len(empty))
        raw = json.dumps(value).encode(); self.assertEqual(len(raw), MAX_MANIFEST_BYTES)
        self.check(raw=raw)
        self.reject(raw=raw + b" ")

    @unittest.skipUnless(os.name == "posix", "POSIX safety API")
    def test_symlinks_fifo_and_path_traversal(self):
        write_bundle(self.root)
        target = self.root / "manifest.json"; saved = target.read_bytes(); target.unlink()
        target.symlink_to(self.root.parent / "outside")
        with self.assertRaises(ValueError): validate_prediction_bundle_schema(self.root)
        target.unlink(); os.mkfifo(target)
        with self.assertRaises(ValueError): validate_prediction_bundle_schema(self.root)
        target.unlink(); target.write_bytes(saved)
        with self.assertRaises(ValueError): validate_prediction_bundle_schema(self.root / ".." / "run")
        link = self.root.parent / "link"; link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError): validate_prediction_bundle_schema(link)

    def test_final_metadata_race_detected(self):
        from groupbench import prediction_schema as schema
        write_bundle(self.root)
        original = schema._predictions
        def mutate(raw, count, **kwargs):
            original(raw, count, **kwargs)
            (self.root / "predictions.csv").write_bytes(b"changed after read")
        with patch.object(schema, "_predictions", mutate), self.assertRaisesRegex(ValueError, "changed"):
            validate_prediction_bundle_schema(self.root)

    def test_cli_separate_command_and_no_fit(self):
        from groupbench.cli import main
        write_bundle(self.root, manifest("1.0"))
        with patch("groupbench.cli.fit_predict", side_effect=AssertionError("must not fit")), patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(main(["validate-prediction-bundle", str(self.root)]), 0)
            self.assertIn("unavailable", output.getvalue())
            self.assertIn("Additional manifest fields", output.getvalue())
        with patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(main(["verify", str(self.root)]), 0)
            self.assertIn("Byte integrity only", output.getvalue())

    def test_cli_rejects_contradictory_declared_target_group_and_feature_roles(self):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        outcomes = self.root.parent / "outcomes.csv"
        outcomes.write_text("row_position,group,observed\n0,A,1\n1,B,2\n")
        commands = [
            ["validate-prediction-bundle", str(self.root)],
            ["score-predictions", "--run-dir", str(self.root), "--outcomes", str(outcomes)],
        ]
        for roles in ({"target": "voltage", "group": "batch"},
                      {"target": "response", "group": "voltage"},
                      {"target": "response", "group": "response"},
                      {"target": "response", "group": 1},
                      {"target": "response", "group": "batch"},
                      {}):  # Legacy narrow manifests may omit both roles.
            with self.subTest(roles=roles):
                value = manifest()
                value["config"].update(roles)
                write_bundle(self.root, value)
                verify_bundle(self.root)
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                valid = not roles or roles == {"target": "response", "group": "batch"}
                for args in commands:
                    reply = subprocess.run([sys.executable, "-m", "groupbench.cli", *args],
                                           env=env, capture_output=True, text=True, timeout=30)
                    self.assertEqual(reply.returncode, 0 if valid else 2, reply.stderr)
                    if not valid:
                        self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_checks_selected_group_median_prediction_constant(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"group": ["a", "b", "c"] * 2, "x": range(6), "y": range(6)})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="group",
                             baselines=("group_median",), inner_splits=2)
        result.write(self.root)
        self.assertEqual(result.manifest["selected_family"], "group_median")
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

        def replay():
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        constant = result.manifest["family_fit_details"]["group_median"]["constant"]
        write_bundle(self.root, result.manifest,
                     csv=f"row_position,prediction\n0,{constant}\n1,{constant + 1}\n".encode())
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("selected group-median refit constant", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_rejects_v13_pooled_score_with_winner_unchanged(self):
        import pandas as pd
        from groupbench import fit_predict

        sizes = [6, 5, 4, 2, 2]
        groups = [group for group, size in zip("abcde", sizes) for _ in range(size)]
        n = len(groups)
        frame = pd.DataFrame({"g": groups, "x": range(n), "y": [float(i*i) for i in range(n)]})
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

        def replay():
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

        for objective in ("mae", "group_mae"):
            with self.subTest(objective=objective):
                result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                                     baselines=("dummy", "group_median"),
                                     inner_splits=2, objective=objective)
                result.write(self.root, overwrite=True)
                self.assertEqual(result.manifest["schema_version"], "1.3")
                self.assertEqual(replay().returncode, 0)
                raw = (self.root / "predictions.csv").read_bytes()
                changed = copy.deepcopy(result.manifest)
                other = next(r for r in changed["inner_selection"]
                             if r["candidate"] != changed["selected_candidate"])
                other["selection_score"] *= 1.5
                self.assertGreater(other["selection_score"], 0.0)
                write_bundle(self.root, changed, csv=raw)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("pooled extended inner selection score", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_binds_v13_selected_prediction_candidate_to_inner_scores(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "x": range(18), "y": range(18)})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                             baselines=("ridge", "group_median"), inner_splits=3)
        result.write(self.root)
        self.assertEqual(result.manifest["schema_version"], "1.3")
        raw = (self.root / "predictions.csv").read_bytes()
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        changed = copy.deepcopy(result.manifest)
        selected = changed["selected_candidate"]
        self.assertGreater(min(r["selection_score"] for r in changed["inner_selection"]), 0.0)
        other = next(r for r in changed["inner_selection"]
                     if r["family"] == "ridge" and r["candidate"] != selected)
        other["selection_score"] = 0.0
        write_bundle(self.root, changed, csv=raw)
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("selected extended candidate", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cli_rejects_repeated_held_groups_in_v13_prediction_receipt(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "x": range(18), "y": range(18)})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                             baselines=("group_median",), inner_splits=3)
        result.write(self.root)
        self.assertEqual(result.manifest["schema_version"], "1.3")
        raw = (self.root / "predictions.csv").read_bytes()
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        changed = copy.deepcopy(result.manifest)
        first, second, _ = changed["inner_folds"]
        for key in ("train_groups", "test_groups"):
            self.assertEqual(len(first[key]), len(second[key]))
            second[key] = first[key][:]
        write_bundle(self.root, changed, csv=raw)
        self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        reply = replay()
        self.assertEqual(reply.returncode, 2, reply.stderr)
        self.assertIn("inner group identities", reply.stderr)
        self.assertFalse(reply.stdout)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

        # Narrow historical extension receipts retain counts, not names.
        for fold in changed["inner_folds"]:
            fold.pop("train_groups")
            fold.pop("test_groups")
        write_bundle(self.root, changed, csv=raw)
        self.assertEqual(replay().returncode, 0)

    def test_cli_checks_total_extended_inner_held_coverage(self):
        import pandas as pd
        from groupbench import fit_predict

        frame = pd.DataFrame({"g": list("abcdef") * 3, "x": range(18), "y": range(18)})
        result = fit_predict(frame, frame[["x"]].head(2), target="y", group="g",
                             baselines=("dummy", "group_median"), inner_splits=3)
        self.assertEqual(result.manifest["schema_version"], "1.3")
        result.write(self.root)
        raw = (self.root / "predictions.csv").read_bytes()
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [sys.executable, "-m", "groupbench.cli", "validate-prediction-bundle", str(self.root)]

        def replay():
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)

        self.assertEqual(replay().returncode, 0)
        for field in ("rows", "groups"):
            with self.subTest(field=field):
                value = copy.deepcopy(result.manifest)
                audit = value["inner_folds"][0]
                candidate = next(r for r in value["inner_selection"] if r["family"] == "group_median")
                fit = candidate["inner_fit_details"][0]
                if field == "rows":
                    audit["test_rows"] -= 1
                    audit["train_rows"] += 1
                    fit["test_rows"] -= 1
                    fit["train_rows"] += 1
                    fit["details"]["training_rows"] += 1
                else:
                    audit["test_group_count"] -= 1
                    audit["train_group_count"] += 1
                    fit["details"]["training_groups"] += 1
                # Individual fold totals and corresponding fit-detail
                # declarations still match, but row/group coverage does not.
                write_bundle(self.root, value, csv=raw)
                self.assertEqual(verify_bundle(self.root).bundle_type, "prediction")
                before = {p.name: p.read_bytes() for p in self.root.iterdir()}
                reply = replay()
                self.assertEqual(reply.returncode, 2, reply.stderr)
                self.assertIn("inner held coverage", reply.stderr)
                self.assertFalse(reply.stdout)
                self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_actual_writer_both_encodings(self):
        from groupbench import fit_predict, make_materials_fixture
        frame = make_materials_fixture(4, 2, 7)
        # Column names come from the documented fixture, not inferred identifiers.
        self.assertIn("response", frame.columns)
        features = [c for c in frame if c not in ("response", "batch")]
        for encoding in ("legacy-v1", "distinct-v2"):
            result = fit_predict(frame, frame[features].iloc[:2], target="response", group="batch",
                                 inner_splits=2, baselines=("dummy",), categorical_encoding=encoding)
            out = self.root / encoding
            result.write(out)
            checked = validate_prediction_bundle_schema(out)
            self.assertEqual(checked.schema_version, "1.1" if encoding == "legacy-v1" else "1.2")


if __name__ == "__main__":
    unittest.main()
