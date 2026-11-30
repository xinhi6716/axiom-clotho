"""Opt-in bounded consistency checks, not scientific validation or model loading."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
import os
import re

from .verification import (
    MAX_CHECKSUM_BYTES, PREDICTION_FILES, _checksum_records,
    _open_run_directory, _read_file, _reject_stale_evaluation, _signature,
)

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_PREDICTION_CSV_BYTES = 4 * 1024 * 1024
MAX_ROWS = 20000
MAX_FEATURES = 100
_FLAGS = ("missing_value", "numeric_outside_training_range", "unseen_category",
          "non_missing_value_in_all_missing_training_feature")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


@dataclass(frozen=True)
class PredictionSchemaResult:
    contract_version: str
    schema_version: str
    n_predictions: int
    n_features: int
    input_support: str
    payload_bytes: int
    checked_scope: str = "checksums_prediction_rows_feature_names_support_count_consistency"
    unchecked_metadata: str = "other_manifest_fields_not_validated"


def _fail(message):
    raise ValueError("Prediction bundle schema: " + message)


def _count(value, maximum, *, positive=False):
    if type(value) is not int or not (int(positive) <= value <= maximum):
        _fail("count is not an integer in its documented population bound.")
    return value


def _object(value):
    if not isinstance(value, dict):
        _fail("required metadata object is missing or invalid.")
    return value


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            _fail("duplicate JSON object keys are forbidden.")
        obj[key] = value
    return obj


def _number(token):
    if len(token) > 100:
        _fail("JSON numeric token exceeds 100 characters.")
    value = float(token)
    if not math.isfinite(value):
        _fail("JSON numeric values must be finite.")
    # A nonzero score rounding to zero changes a strict numeric comparison
    # into a tie. Inspect the significand, not the exponent or the zero sign.
    if value == 0.0 and any(ch in "123456789" for ch in token.lower().split("e", 1)[0]):
        _fail("JSON nonzero numeric underflow to zero is unsupported.")
    return value


def _integer(token):
    if len(token) > 100:
        _fail("JSON numeric token exceeds 100 characters.")
    return int(token)


def _constant(_token):
    _fail("JSON nonfinite constants are forbidden.")


def _manifest(raw):
    try:
        return _object(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                                  parse_float=_number, parse_int=_integer,
                                  parse_constant=_constant))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Prediction bundle schema: invalid bounded UTF-8 JSON.") from exc


def _text(value):
    return isinstance(value, str) and bool(value) and "\0" not in value


def _saved_feature_name(value):
    # JSON escapes can retain a surrogate that cannot be encoded in the
    # writer's UTF-8 feature fingerprint. Keep whitespace identities intact.
    return _text(value) and (value.isascii() or re.search(r"[\ud800-\udfff]", value) is None)


def _saved_group_identity(value):
    # Same final text identity guard as the writer, with no numeric coercion
    # or trimming at replay.
    return _saved_feature_name(value) and bool(value.strip())


def _union(union, components, population):
    """Necessary bounds only. Overlap cannot be reconstructed from aggregates."""
    if not max(components, default=0) <= union <= min(population, sum(components)):
        _fail("aggregate union count is inconsistent with component counts.")


def _support(support, feature_schema, n_train, n_pred):
    support = _object(support)
    if (support.get("schema_version") != "1.0"
            or support.get("reference") != "full_training_features_before_imputation"
            or support.get("action") != "diagnostic_only_no_input_changes"):
        _fail("unsupported input-support schema or reference/action.")
    if (_count(support.get("n_training_rows"), MAX_ROWS, positive=True) != n_train
            or _count(support.get("n_prediction_rows"), MAX_ROWS, positive=True) != n_pred):
        _fail("input-support row counts differ from manifest counts.")
    flags = _object(support.get("row_flag_counts"))
    if set(flags) != set(_FLAGS):
        _fail("input-support row flag keys must match version 1.0.")
    counts = {key: _count(flags[key], n_pred) for key in _FLAGS}
    any_flag = _count(support.get("rows_with_any_flag"), n_pred)
    _union(any_flag, list(counts.values()), n_pred)
    features = support.get("features")
    if not isinstance(features, list) or len(features) != len(feature_schema):
        _fail("input-support feature count differs from feature schema.")
    components = {key: [] for key in _FLAGS}
    per_feature_flagged = []
    numeric_unsupported = 0
    seen_training_unseen_capacity = 0
    all_missing_feature_query_missing = []
    other_query_missing_capacity = 0
    for spec, item in zip(feature_schema, features):
        item = _object(item)
        if item.get("name") != spec["name"] or item.get("kind") not in ("numeric", "categorical"):
            _fail("input-support feature names/order or kind are inconsistent.")
        # These normalized dtype spellings have a fixed meaning in the
        # writer. Do not infer the meaning of other historical declarations.
        expected_kind = {"float64": "numeric", "object": "categorical"}.get(spec["dtype"])
        if expected_kind is not None and item["kind"] != expected_kind:
            _fail("input-support kind differs from the retained feature dtype.")
        train_missing = _count(item.get("training_missing_count"), n_train)
        missing = _count(item.get("prediction_missing_count"), n_pred)
        unsupported = _count(item.get("prediction_non_missing_without_training_values_count"), n_pred)
        all_missing = train_missing == n_train
        expected = "unavailable_all_missing" if all_missing else "observed_non_missing_values"
        if item.get("training_support") != expected or unsupported != (n_pred - missing if all_missing else 0):
            _fail("feature missingness/support counts are inconsistent.")
        if all_missing:
            all_missing_feature_query_missing.append(missing)
        else:
            other_query_missing_capacity += missing
        components["missing_value"].append(missing)
        components["non_missing_value_in_all_missing_training_feature"].append(unsupported)
        if item["kind"] == "numeric":
            numeric_unsupported += unsupported
            if "unseen_category_count" in item:
                _fail("numeric support contains a categorical count.")
            # Require keys even when their values must be null.
            if not {"below_training_min_count", "above_training_max_count"} <= set(item):
                _fail("numeric support count keys are missing.")
            below, above = item["below_training_min_count"], item["above_training_max_count"]
            if all_missing:
                if below is not None or above is not None:
                    _fail("all-missing numeric support must use null range counts.")
                outside = 0
            else:
                below, above = _count(below, n_pred), _count(above, n_pred)
                outside = below + above
                if outside + missing > n_pred:
                    _fail("numeric range and missing counts exceed the population.")
            components["numeric_outside_training_range"].append(outside)
            # Missing, observed-range violations, and unsupported non-missing
            # values are disjoint within one numeric feature.
            per_feature_flagged.append(missing + outside + unsupported)
        else:
            if {"below_training_min_count", "above_training_max_count"} & set(item):
                _fail("categorical support contains numeric range counts.")
            unseen = _count(item.get("unseen_category_count"), n_pred)
            if unseen + missing > n_pred or (all_missing and unseen != n_pred - missing):
                _fail("categorical unseen/missing counts are inconsistent.")
            components["unseen_category"].append(unseen)
            if not all_missing:
                seen_training_unseen_capacity += unseen
            # Unsupported all-missing-source values already count as unseen.
            per_feature_flagged.append(missing + unseen)
    for key in _FLAGS:
        _union(counts[key], components[key], n_pred)
    # A categorical unsupported row is always unseen. Only unsupported
    # numeric rows can raise the combined count above the unseen union.
    if counts["non_missing_value_in_all_missing_training_feature"] > counts["unseen_category"] + numeric_unsupported:
        _fail("aggregate unsupported count exceeds unseen categorical and unsupported numeric capacity.")
    # In the opposite direction, only features with some observed
    # training categories can add unseen rows not already unsupported.
    if counts["unseen_category"] > (counts["non_missing_value_in_all_missing_training_feature"]
                                    + seen_training_unseen_capacity):
        _fail("aggregate unseen count exceeds unsupported and observed-category capacity.")
    # On an all-missing training feature, an unsupported query row is
    # precisely a row that is not missing there. The complement of the
    # aggregate unsupported union is therefore the *common intersection*
    # of the corresponding query missing sets.
    if all_missing_feature_query_missing:
        size = len(all_missing_feature_query_missing)
        incidence = sum(all_missing_feature_query_missing)
        intersection = n_pred - counts["non_missing_value_in_all_missing_training_feature"]
        missing_union = counts["missing_value"]
        minimum = max(max(all_missing_feature_query_missing), intersection,
                      missing_union - other_query_missing_capacity)
        maximum = min(missing_union, incidence)
        # Outside the common intersection each row in the bucket union
        # occurs in one to size-1 sets. Bound total incidence without
        # asserting actual per-row memberships or cross-feature disjointness.
        if (minimum > maximum or incidence < minimum + (size - 1) * intersection
                or incidence > (size - 1) * maximum + intersection):
            _fail("aggregate missing and unsupported counts contradict all-missing feature complements.")
    if any_flag < max(per_feature_flagged, default=0):
        _fail("aggregate union is below a feature's necessarily distinct flagged rows.")


def _kernel_details(value, rows, seed, alpha=None):
    """Check bounded saved metadata consistency, not authenticity or execution."""
    value = _object(value)
    keys = {"implementation", "training_rows", "transformed_features", "rank_cap",
            "effective_n_components", "gamma_policy", "gamma", "random_state",
            "basis_sampling", "basis_indices_sha256", "alpha", "solver", "threads",
            "training_map_bytes", "map_byte_limit"}
    if set(value) != keys:
        _fail("extended kernel detail fields differ.")
    width = _count(value["transformed_features"], 6400, positive=True)
    k = min(64, rows)
    constants = {"implementation": "bounded-nystroem-rbf-ridge-v1", "training_rows": rows,
                 "rank_cap": 64, "effective_n_components": k,
                 "gamma_policy": "inverse_transformed_width", "random_state": seed,
                 "basis_sampling": "uniform_training_rows_without_replacement",
                 "solver": "svd", "threads": 1, "training_map_bytes": rows * k * 8,
                 "map_byte_limit": 16 * 1024 * 1024}
    for key, expected in constants.items():
        if type(value[key]) is not type(expected) or value[key] != expected:
            _fail("extended kernel details conflict with the saved schedule.")
    gamma = value["gamma"]
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma != 1.0 / width:
        _fail("extended kernel bandwidth differs from transformed width.")
    if type(value["alpha"]) not in (int, float) or value["alpha"] not in (0.1, 1.0, 10.0) or (alpha is not None and value["alpha"] != alpha):
        _fail("extended kernel regularization differs from the declared grid.")
    digest = value["basis_indices_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        _fail("extended kernel basis digest must be a SHA-256 token.")
    return value


def _median_details(value, rows, groups):
    value = _object(value)
    if set(value) != {"implementation", "training_rows", "training_groups",
                      "transformed_features", "constant", "weight_rule", "tie_break"}:
        _fail("extended median detail fields differ.")
    _count(value["transformed_features"], 6400, positive=True)
    expected = {"implementation": "group-balanced-lower-median-v1", "training_rows": rows,
                "training_groups": groups, "weight_rule": "equal_training_group_then_equal_row",
                "tie_break": "lower_observed_target"}
    for key, item in expected.items():
        if type(value[key]) is not type(item) or value[key] != item:
            _fail("extended median details conflict with the saved schedule.")
    if type(value["constant"]) not in (int, float) or not math.isfinite(value["constant"]):
        _fail("extended median constant must be finite.")


def _extension_families(value, config, *, allow_empty=False):
    baselines = config.get("baselines")
    known = ("dummy", "ridge", "extra_trees", "nystroem_ridge", "group_median")
    if (not isinstance(baselines, list) or not baselines
            or any(not isinstance(f, str) or f not in known for f in baselines)
            or len(set(baselines)) != len(baselines)):
        _fail("extended baseline coverage differs.")
    optional = [family for family in ("group_median", "nystroem_ridge") if family in baselines]
    if ((not optional and not allow_empty) or value.get("capabilities") != [family + "-v1" for family in optional]
            or config.get("categorical_encoding") not in ("legacy-v1", "distinct-v2")):
        _fail("extended capabilities or encoding differ from requested families.")
    return optional


def _check_prediction_inner_group_identities(audits, prefix="extended"):
    """Tie retained group names across folds, without authenticating the source."""
    if not any("train_groups" in fold or "test_groups" in fold for fold in audits):
        return  # Narrow historical receipts can retain only the counts.
    error = f"{prefix} inner group identities must partition one roster and hold each group out once."
    population, held = None, set()
    for fold in audits:
        train, test = fold.get("train_groups"), fold.get("test_groups")
        if (not isinstance(train, list) or not isinstance(test, list)
                or len(train) != fold["train_group_count"] or len(test) != fold["test_group_count"]
                or any(not _saved_group_identity(g) for side in (train, test) for g in side)
                or type(fold.get("overlap_count")) is not int or fold["overlap_count"] != 0):
            _fail(error)
        train_set, test_set = set(train), set(test)
        roster = train_set | test_set
        if (train != sorted(train_set) or test != sorted(test_set)
                or train_set & test_set or held & test_set
                or (population is not None and roster != population)):
            _fail(error)
        population = roster
        held.update(test_set)
    if held != population:
        _fail(error)


def _check_greedy_inner_load_bound(audits, prefix):
    """Bound grouped fold loads even when the source group sizes are absent."""
    least_rows = min(audit["test_rows"] for audit in audits)
    for audit in audits:
        rows, groups = audit["test_rows"], audit["test_group_count"]
        # Immediately before the last group was put into this fold, its load
        # was the global minimum. That minimum can only increase afterward.
        # Largest-first scheduling makes the last group no larger than the
        # mean group size in the fold. No seed or source rows are needed.
        if rows - least_rows > rows // groups:
            _fail(f"{prefix} inner held-out loads are impossible for the greedy grouped schedule.")


def _check_prediction_inner_fold_counts(audits, rows, groups, inner_splits, prefix="extended"):
    if not isinstance(audits, list) or len(audits) != inner_splits:
        _fail(f"{prefix} inner fold coverage differs.")
    held_rows = held_groups = 0
    for fold, audit in enumerate(audits):
        audit = _object(audit)
        train = _count(audit.get("train_rows"), rows, positive=True)
        test = _count(audit.get("test_rows"), rows, positive=True)
        train_groups = _count(audit.get("train_group_count"), min(train, groups), positive=True)
        test_groups = _count(audit.get("test_group_count"), min(test, groups), positive=True)
        if train_groups + test_groups != groups:
            _fail(f"{prefix} inner fold group counts differ.")
        if type(audit.get("fold")) is not int or audit["fold"] != fold or train + test != rows:
            _fail(f"{prefix} inner fold row counts differ.")
        held_rows += test
        held_groups += test_groups
    # A complete grouped-validation schedule holds out every original
    # training row and group once. Per-fold complements alone are weaker.
    if (held_rows, held_groups) != (rows, groups):
        _fail(f"{prefix} inner held coverage differs from the declared training population.")


def _optional_selection_metadata(value, rows, groups, inner_splits, seed, optional, *, width_profile=None):
    """Check saved extension details/counts, never authenticate or replay fits."""
    _count(seed, 2**32 - 1)
    audits = value.get("inner_folds")
    _check_prediction_inner_fold_counts(audits, rows, groups, inner_splits)
    records = value.get("inner_selection")
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        _fail("extended selection records are missing or invalid.")
    inner_widths = {}
    for family in optional:
        family_records = [record for record in records if record.get("family") == family]
        if family == "nystroem_ridge":
            alphas = (0.1, 1.0, 10.0)
        elif family == "group_median":
            alphas = (None,)
        else:
            _fail("unknown optional family in the v1 detail contract.")
        if len(family_records) != len(alphas):
            _fail("extended candidate coverage differs.")
        fold_basis = {}
        for record, alpha in zip(family_records, alphas):
            expected = f"nystroem_ridge_alpha_{alpha:g}" if alpha is not None else "group_median_lower"
            if record.get("candidate") != expected:
                _fail("extended candidate order differs.")
            details = record.get("inner_fit_details")
            if not isinstance(details, list) or len(details) != inner_splits:
                _fail("extended per-fit coverage differs.")
            for fold, (item, audit) in enumerate(zip(details, audits)):
                item = _object(item)
                for key, expected in (("inner_fold", fold), ("train_rows", audit["train_rows"]), ("test_rows", audit["test_rows"])):
                    if type(item.get(key)) is not int or item[key] != expected:
                        _fail("extended per-fit row counts differ.")
                if family == "nystroem_ridge":
                    kernel = _kernel_details(item.get("details"), audit["train_rows"], seed, alpha)
                    # Alpha changes only the ridge penalty. All candidates
                    # for one split use the same preprocessing and landmarks.
                    basis = (kernel["transformed_features"], kernel["basis_indices_sha256"])
                    if fold_basis.setdefault(fold, basis) != basis:
                        _fail("kernel basis differs across alpha candidates in one fold.")
                elif family == "group_median":
                    _median_details(item.get("details"), audit["train_rows"], audit["train_group_count"])
                # GroupMedian and Nyström use the same fitted preprocessing
                # on this exact training slice. No feature values are needed.
                width = item["details"]["transformed_features"]
                if inner_widths.setdefault(fold, width) != width:
                    _fail("extended preprocessing widths differ for the same inner training slice.")
    final = _object(value.get("family_fit_details"))
    if set(final) != set(optional):
        _fail("extended final-refit coverage differs.")
    for family in optional:
        if family == "nystroem_ridge":
            kernel = _kernel_details(final[family], rows, seed)
            candidate = f"nystroem_ridge_alpha_{kernel['alpha']:g}"
            # Prediction v1.3 may lack family winners for nonselected
            # families; only reconcile declarations that it retains.
            family_winners = value.get("family_candidates")
            if (("family_candidates" in value
                 and _object(family_winners).get(family) != candidate)
                    or (value.get("selected_family") == family
                        and value.get("selected_candidate") != candidate)):
                _fail("kernel refit regularization differs from the declared candidate.")
        elif family == "group_median":
            _median_details(final[family], rows, groups)
        else:
            _fail("unknown optional family in the v1 detail contract.")
    final_widths = {final[family]["transformed_features"] for family in optional}
    if len(final_widths) > 1:
        _fail("extended preprocessing widths differ for the same final training slice.")
    # The older prediction schemas also retain the source feature roster.
    # Count consistency between families cannot catch a shared impossible width.
    for fold, width in inner_widths.items():
        _check_transformed_width(width, audits[fold]["train_rows"], width_profile, protocol="extended")
    for width in final_widths:
        _check_transformed_width(width, rows, width_profile, protocol="extended")


_DOMAIN_FIELDS = {"inner_strategy", "domain", "domain_values_sha256", "group_domains", "n_domains", "inner_splits_per_outer"}


# Frozen domain-inner-v1 format contract, not a lookup of installed model defaults.
# A different candidate grid requires a new protocol/schema contract.
_DOMAIN_GRID_V1 = {
    "dummy": (("dummy_mean", {"strategy": "mean"}),),
    "ridge": tuple((f"ridge_alpha_{a:g}", {"alpha": a}) for a in (0.1, 1.0, 10.0)),
    "extra_trees": tuple((f"extra_trees_depth_{d or 'none'}",
                          {"max_depth": d, "n_estimators": 64, "min_samples_leaf": 2}) for d in (6, None)),
    "group_median": (("group_median_lower", {}),),
    "nystroem_ridge": tuple((f"nystroem_ridge_alpha_{a:g}", {"alpha": a, "rank_cap": 64})
                           for a in (0.1, 1.0, 10.0)),
}
_DOMAIN_AUDIT_FIELDS = {"train_domains", "test_domains", "train_domain_count",
                        "test_domain_count", "domain_overlap_count"} | _DOMAIN_FIELDS


def _reject_domain_audits(value):
    """Reject explicit incompatible declarations, not unrelated legacy metadata."""
    if _DOMAIN_AUDIT_FIELDS & set(value):
        _fail("domain audit fields require a domain selection schema.")
    audits = value.get("inner_folds")
    if isinstance(audits, list):
        for audit in audits:
            if isinstance(audit, dict) and _DOMAIN_AUDIT_FIELDS & set(audit):
                _fail("domain audit fields require a domain selection schema.")


def _domain_candidates(config):
    return [{"name": name, "family": family, "params": params}
            for family in config["baselines"] for name, params in _DOMAIN_GRID_V1[family]]


def _check_extended_v1_selected_candidate(manifest, config, *, receipt_kind="extended"):
    if "selected_candidate" not in manifest:
        return  # Historical narrow receipts can retain extension-only evidence.
    # Both frozen v1 protocols use the same candidate grid/order; their
    # difference is which groups are held out, not the available recipes.
    candidates = _domain_candidates(config)
    records = manifest["inner_selection"]
    if not isinstance(records, list) or len(records) != len(candidates):
        _fail(f"selected {receipt_kind} candidate requires the complete frozen score ledger.")
    for record, candidate in zip(records, candidates):
        record = _object(record)
        score = record.get("selection_score")
        if (record.get("candidate") != candidate["name"] or record.get("family") != candidate["family"]
                or not _same_declaration(record.get("params"), candidate["params"])
                or record.get("objective") != config.get("selection_objective")
                or record.get("objective") not in ("mae", "group_mae")
                or type(score) not in (int, float) or score < 0
                or (type(score) is float and not math.isfinite(score))):
            _fail(f"selected {receipt_kind} candidate ledger differs from the frozen grid or objective.")
    winner = min(records, key=lambda record: record["selection_score"])
    if (manifest["selected_candidate"], manifest["selected_family"]) != (winner["candidate"], winner["family"]):
        _fail(f"selected {receipt_kind} candidate differs from saved scores and candidate tie order.")

    # Earlier checks already bind these positive held-out counts to the
    # complete grouped-validation schedule. True inner predictions are absent.
    key = "test_group_count" if config["selection_objective"] == "group_mae" else "test_rows"
    weights = [fold[key] for fold in manifest["inner_folds"]]
    total = sum(weights)
    for record in records:
        scores = record.get("inner_fold_scores")
        if (not isinstance(scores, list) or len(scores) != len(weights)
                or any(type(x) not in (int, float) or x < 0
                       or (type(x) is float and not math.isfinite(x)) for x in scores)):
            _fail(f"pooled {receipt_kind} inner selection score requires finite nonnegative scores for all folds.")
        maximum = max(scores)
        pooled = 0.0 if maximum == 0 else maximum * math.fsum(
            (x / maximum) * (weight / total) for x, weight in zip(scores, weights))
        saved = record["selection_score"]
        if ((saved == 0) != (maximum == 0) or not math.isfinite(pooled)
                or not math.isclose(saved, pooled, rel_tol=1e-10, abs_tol=0.0)):
            _fail(f"pooled {receipt_kind} inner selection score differs from retained weighted fold scores.")


def _same_declaration(actual, expected):
    # Reject bools masquerading as numeric parameters, but allow JSON 1 / 1.0.
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(_same_declaration(actual[k], v) for k, v in expected.items()))
    if type(expected) in (int, float):
        return type(actual) in (int, float) and actual == expected
    return type(actual) is type(expected) and actual == expected


# Frozen group-only extended-families-v2 contracts. Keep these declarations
# separate from both installed model defaults and the domain-inner-v1 grid.
_EXTENDED_FAMILIES_V2 = ("dummy", "ridge", "extra_trees", "nystroem_ridge",
                         "group_median", "group_balanced_ridge")
_EXTENDED_CAPABILITIES_V2 = ("group_median", "nystroem_ridge", "group_balanced_ridge")
_EXTENDED_GRID_V2 = {
    "dummy": (("dummy_mean", {"strategy": "mean"}),),
    "ridge": tuple((f"ridge_alpha_{a:g}", {"alpha": a}) for a in (0.1, 1.0, 10.0)),
    "extra_trees": tuple((f"extra_trees_depth_{d or 'none'}",
                          {"max_depth": d, "n_estimators": 64, "min_samples_leaf": 2}) for d in (6, None)),
    "group_median": (("group_median_lower", {}),),
    "nystroem_ridge": tuple((f"nystroem_ridge_alpha_{a:g}", {"alpha": a, "rank_cap": 64})
                           for a in (0.1, 1.0, 10.0)),
    "group_balanced_ridge": tuple((f"group_balanced_ridge_alpha_{a:g}", {"alpha": a})
                                 for a in (0.1, 1.0, 10.0)),
}
_GROUP_FIT_AUDIT_V2 = frozenset({"fold", "train_rows", "test_rows", "train_group_count",
                               "test_group_count", "overlap_count", "train_groups", "test_groups"})
_SELECTION_RECORD_V2 = frozenset({"candidate", "family", "params", "selection_score",
                                "objective", "inner_fold_scores"})
_RIDGE_DETAILS_V1 = frozenset({"implementation", "training_rows", "training_groups",
    "transformed_features", "alpha", "solver", "tol", "max_iter", "fit_intercept", "copy_X",
    "positive", "threads", "fitting_loss", "weight_rule", "normalization",
    "preprocessing_weighting", "min_training_group_size", "max_training_group_size",
    "min_row_weight", "max_row_weight", "sum_row_weights"})
_WEIGHT_REL_TOL = 64 * 2.0 ** -52


def _reject_ridge_v2_markers(value):
    """Reject explicit new-family declarations when a bundle claims an old schema."""
    if not isinstance(value, dict):
        return
    objects = [value]
    outer = value.get("outer_folds")
    if isinstance(outer, list):
        objects.extend(item for item in outer if isinstance(item, dict))
    config = value.get("config")
    if isinstance(config, dict):
        baselines = config.get("baselines")
        if isinstance(baselines, list) and "group_balanced_ridge" in baselines:
            _fail("group_balanced_ridge requires the extended-families-v2 schema.")
        candidates = config.get("candidates")
        if isinstance(candidates, list):
            objects.extend(item for item in candidates if isinstance(item, dict))
    for obj in objects:
        caps = obj.get("capabilities")
        if isinstance(caps, list) and "group_balanced_ridge-v1" in caps:
            _fail("group_balanced_ridge capability requires the extended-families-v2 schema.")
        records = obj.get("inner_selection")
        inspected = [obj] + (records if isinstance(records, list) else [])
        final = obj.get("family_fit_details")
        winners = obj.get("family_candidates")
        if any(isinstance(d, dict) and "group_balanced_ridge" in d for d in (final, winners)):
            _fail("group_balanced_ridge refit metadata requires the extended-families-v2 schema.")
        if isinstance(final, dict):
            inspected.extend(final.values())
        for item in inspected:
            if not isinstance(item, dict):
                continue
            for key in ("name", "candidate", "family", "selected_candidate", "selected_family", "implementation"):
                token = item.get(key)
                if isinstance(token, str) and (token.startswith("group_balanced_ridge") or token == "group-balanced-ridge-v1"):
                    _fail("group_balanced_ridge metadata requires the extended-families-v2 schema.")
            details = item.get("inner_fit_details")
            if isinstance(details, list):
                for fit in details:
                    if (isinstance(fit, dict) and isinstance(fit.get("details"), dict)
                            and fit["details"].get("implementation") == "group-balanced-ridge-v1"):
                        _fail("group_balanced_ridge fit details require the extended-families-v2 schema.")


def _extension_families_v2(value, config):
    baselines = config.get("baselines")
    if (not isinstance(baselines, list) or not baselines
            or any(type(f) is not str or f not in _EXTENDED_FAMILIES_V2 for f in baselines)
            or len(set(baselines)) != len(baselines) or "group_balanced_ridge" not in baselines):
        _fail("extended-families-v2 requires explicit group_balanced_ridge and known unique families.")
    optional = [f for f in _EXTENDED_CAPABILITIES_V2 if f in baselines]
    if (value.get("capabilities") != [f + "-v1" for f in optional]
            or config.get("categorical_encoding") not in ("legacy-v1", "distinct-v2")):
        _fail("extended-families-v2 capabilities or encoding differ.")
    if type(config.get("threads")) is not int or config["threads"] != 1:
        _fail("extended-families-v2 requires the single-thread recipe.")
    candidates = [{"name": name, "family": family, "params": params}
                  for family in baselines for name, params in _EXTENDED_GRID_V2[family]]
    declared = config.get("candidates")
    if (not isinstance(declared, list) or len(declared) != len(candidates)
            or any(not _same_declaration(a, b) for a, b in zip(declared, candidates))):
        _fail("extended-families-v2 candidate declaration differs from the frozen grid.")
    return optional, candidates


def _balanced_ridge_details(value, rows, groups, alpha, group_sizes=None):
    """Validate finite summary arithmetic; metadata cannot authenticate fitting."""
    value = _object(value)
    if set(value) != _RIDGE_DETAILS_V1:
        _fail("group-balanced Ridge detail fields differ.")
    _count(value["transformed_features"], 6400, positive=True)
    expected = {"implementation": "group-balanced-ridge-v1", "training_rows": rows,
        "training_groups": groups, "solver": "lsqr", "max_iter": None,
        "fit_intercept": True, "copy_X": True, "positive": False, "threads": 1,
        "fitting_loss": "weighted_squared_error", "weight_rule": "equal_training_group_then_equal_row",
        "normalization": "sum_training_rows", "preprocessing_weighting": "unweighted_training_rows"}
    for key, item in expected.items():
        if type(value[key]) is not type(item) or value[key] != item:
            _fail("group-balanced Ridge details conflict with the declared fit recipe or counts.")
    for key, item in (("alpha", alpha), ("tol", 1e-4)):
        if type(value[key]) not in (int, float) or value[key] != item:
            _fail("group-balanced Ridge alpha or tolerance differs from the declared recipe.")
    smallest = _count(value["min_training_group_size"], rows, positive=True)
    largest = _count(value["max_training_group_size"], rows, positive=True)
    if (smallest > largest or not groups * smallest <= rows <= groups * largest
            or (groups == 1 and smallest != largest)
            or (groups > 1 and not smallest + largest + (groups - 2) * smallest <= rows
                <= smallest + largest + (groups - 2) * largest)):
        _fail("group-balanced Ridge group-size summaries cannot cover the declared rows.")
    if group_sizes is not None and (smallest != min(group_sizes) or largest != max(group_sizes)):
        _fail("group-balanced Ridge group-size summaries differ from retained rows.")
    for key, target in (("min_row_weight", rows / (groups * largest)),
                        ("max_row_weight", rows / (groups * smallest)), ("sum_row_weights", float(rows))):
        actual = value[key]
        if (type(actual) not in (int, float) or not math.isfinite(actual) or actual <= 0
                or not math.isclose(actual, target, rel_tol=_WEIGHT_REL_TOL, abs_tol=0.0)):
            _fail("group-balanced Ridge weight summaries conflict with the normalized weight rule.")
    return value


def _width_profile(feature_schema, feature_population):
    # Only interpret the normalized dtype spellings emitted by this writer.
    # An omitted historical roster or an unrecognized dtype is not enough
    # to recover numeric versus categorical preprocessing assignments.
    if not isinstance(feature_schema, list) or not 1 <= len(feature_schema) <= MAX_FEATURES:
        return None
    numeric, category_caps = 0, []
    for record in feature_schema:
        dtype = record.get("dtype") if isinstance(record, dict) else None
        if type(dtype) is not str or dtype not in ("float64", "object"):
            return None
        if dtype == "float64":
            numeric += 1
        else:
            cap = 64
            # Evaluation, unlike prediction, may retain validated missing
            # counts over its full source cohort. A subset cannot contain
            # more distinct present values than the full cohort's present
            # rows. The constant imputer adds at most one category.
            if feature_population is not None and "missing_count" in record:
                missing = record["missing_count"]
                cap = min(cap, feature_population - missing + (missing > 0))
            category_caps.append(cap)
    return numeric, category_caps


def _check_transformed_width(width, fit_rows, profile, *, protocol="extended-families-v2"):
    if profile is None:
        return
    numeric, category_caps = profile
    # The frozen recipe retains even an entirely missing feature. Numeric
    # imputation and scaling preserve one column; categorical imputation
    # forms at least one category and one-hot encoding caps width at 64.
    if not numeric + len(category_caps) <= width <= numeric + sum(min(cap, fit_rows) for cap in category_caps):
        _fail(f"{protocol} preprocessing width is impossible for the retained feature roster and fit rows.")


def _extended_selection_v2(value, rows, groups, inner, seed, config, *, group_sizes=None,
                           feature_schema=None, feature_population=None):
    """Strict v2 declarations and retained-count checks, without replaying fits."""
    _count(seed, 2**32 - 1)
    optional = [f for f in _EXTENDED_CAPABILITIES_V2 if f in config["baselines"]]
    candidates = [{"name": name, "family": family, "params": params}
                  for family in config["baselines"] for name, params in _EXTENDED_GRID_V2[family]]
    audits = value.get("inner_folds")
    if not isinstance(audits, list) or len(audits) != inner:
        _fail("extended-families-v2 inner fold coverage differs.")
    population, tested, test_rows = None, set(), 0
    for fold, audit in enumerate(audits):
        audit = _object(audit)
        if set(audit) != _GROUP_FIT_AUDIT_V2:
            _fail("extended-families-v2 group fit audit fields differ.")
        train = _count(audit["train_rows"], rows, positive=True)
        test = _count(audit["test_rows"], rows, positive=True)
        ng_train = _count(audit["train_group_count"], min(train, groups), positive=True)
        ng_test = _count(audit["test_group_count"], min(test, groups), positive=True)
        if (type(audit["fold"]) is not int or audit["fold"] != fold
                or type(audit["overlap_count"]) is not int or audit["overlap_count"] != 0
                or train + test != rows or ng_train + ng_test != groups):
            _fail("extended-families-v2 inner fold counts differ.")
        tr, te = audit["train_groups"], audit["test_groups"]
        if (not isinstance(tr, list) or not isinstance(te, list)
                or any(not _saved_group_identity(g) for g in tr + te)
                or len(tr) != ng_train or len(te) != ng_test
                or len(set(tr)) != len(tr) or len(set(te)) != len(te)
                or tr != sorted(tr) or te != sorted(te) or set(tr) & set(te) or tested & set(te)):
            _fail("extended-families-v2 inner group partition differs.")
        partition = set(tr + te)
        if population is None:
            population = partition
        if partition != population or (group_sizes is not None and partition != set(group_sizes)):
            _fail("extended-families-v2 inner group coverage differs.")
        if group_sizes is not None and (train != sum(group_sizes[g] for g in tr) or test != sum(group_sizes[g] for g in te)):
            _fail("extended-families-v2 inner counts differ from retained rows.")
        tested.update(te)
        test_rows += test
    if tested != population or test_rows != rows:
        _fail("extended-families-v2 inner tests must cover the declared population once.")
    records = value.get("inner_selection")
    if not isinstance(records, list) or len(records) != len(candidates):
        _fail("extended-families-v2 selection candidate coverage differs.")
    objective = config.get("selection_objective")
    if objective not in ("mae", "group_mae"):
        _fail("extended-families-v2 selection objective differs.")
    widths, ridge_summaries, kernel_bases = {}, {}, {}
    feature_profile = _width_profile(feature_schema, feature_population)
    for record, candidate in zip(records, candidates):
        record = _object(record)
        keys = _SELECTION_RECORD_V2 | ({"inner_fit_details"} if candidate["family"] in optional else set())
        if (set(record) != keys or record.get("candidate") != candidate["name"]
                or record.get("family") != candidate["family"] or record.get("objective") != objective
                or not _same_declaration(record.get("params"), candidate["params"])):
            _fail("extended-families-v2 candidate fields, identity, order, parameters or objective differ.")
        scores, score = record["inner_fold_scores"], record["selection_score"]
        if (not isinstance(scores, list) or len(scores) != inner
                or any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in scores)
                or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
            _fail("extended-families-v2 MAE scores must be nonnegative finite fold-complete numbers.")
        count_key, total = (("test_group_count", groups) if objective == "group_mae" else ("test_rows", rows))
        scale = max(scores)
        # Normalize before multiplication so a finite saved score need not
        # overflow merely because a fold contains many rows or groups.
        pooled = 0.0 if scale == 0 else scale * math.fsum(
            (s / scale) * (a[count_key] / total) for s, a in zip(scores, audits))
        # Every test population is nonempty and weights are positive.
        # Numerical tolerance cannot turn a strictly positive fold loss
        # into a declared zero (or a truly zero pool into a positive loss).
        if ((score == 0) != (scale == 0) or not math.isfinite(pooled)
                or not math.isclose(score, pooled, rel_tol=1e-10, abs_tol=1e-12)):
            _fail("extended-families-v2 selection score differs from its pooled fold scores.")
        if candidate["family"] in optional:
            details = record["inner_fit_details"]
            if not isinstance(details, list) or len(details) != inner:
                _fail("extended-families-v2 per-fit detail coverage differs.")
            for fold, (item, audit) in enumerate(zip(details, audits)):
                item = _object(item)
                if set(item) != {"inner_fold", "train_rows", "test_rows", "details"}:
                    _fail("extended-families-v2 per-fit detail wrapper fields differ.")
                for key, expected in (("inner_fold", fold), ("train_rows", audit["train_rows"]), ("test_rows", audit["test_rows"])):
                    if type(item[key]) is not int or item[key] != expected:
                        _fail("extended-families-v2 per-fit counts differ.")
                sizes = None if group_sizes is None else [group_sizes[g] for g in audit["train_groups"]]
                _extended_details_v2(candidate["family"], item["details"], audit["train_rows"],
                                     audit["train_group_count"], seed, candidate["params"], sizes)
                width = item["details"]["transformed_features"]
                if widths.setdefault(fold, width) != width:
                    _fail("extended-families-v2 preprocessing widths differ for the same inner training slice.")
                if candidate["family"] == "nystroem_ridge":
                    # Basis sampling is independent of Ridge alpha and uses
                    # the same seed and training slice for each candidate.
                    digest = item["details"]["basis_indices_sha256"]
                    if kernel_bases.setdefault(fold, digest) != digest:
                        _fail("extended-families-v2 kernel basis differs across alpha candidates in one fold.")
                if candidate["family"] == "group_balanced_ridge":
                    summary = {k: v for k, v in item["details"].items() if k != "alpha"}
                    if not _same_declaration(ridge_summaries.setdefault(fold, summary), summary):
                        _fail("group-balanced Ridge summaries differ across alphas for the same training slice.")
    for fold, width in widths.items():
        _check_transformed_width(width, audits[fold]["train_rows"], feature_profile)
    # Every fit in this selection starts the same seed afresh. Nyström
    # permutes relative row indices, so equal-sized slices have equal hashes
    # even when the source groups or preprocessed widths differ.
    bases_by_rows = {}
    for fold, digest in kernel_bases.items():
        fit_rows = audits[fold]["train_rows"]
        if bases_by_rows.setdefault(fit_rows, digest) != digest:
            _fail("extended-families-v2 kernel basis differs across equal-size inner fits.")
    winner = min(records, key=lambda r: r["selection_score"])
    winners = {f: min((r for r in records if r["family"] == f), key=lambda r: r["selection_score"])
               for f in config["baselines"]}
    if (value.get("selected_candidate") != winner["candidate"] or value.get("selected_family") != winner["family"]
            or value.get("family_candidates") != {f: r["candidate"] for f, r in winners.items()}):
        _fail("extended-families-v2 winners differ from declared scores and candidate tie order.")
    final = _object(value.get("family_fit_details"))
    if set(final) != set(optional):
        _fail("extended-families-v2 final-refit detail coverage differs.")
    sizes = None if group_sizes is None else list(group_sizes.values())
    final_widths = set()
    for family in optional:
        _extended_details_v2(family, final[family], rows, groups, seed, winners[family]["params"], sizes)
        final_widths.add(final[family]["transformed_features"])
    if len(final_widths) != 1:
        _fail("extended-families-v2 preprocessing widths differ for the same final training slice.")
    _check_transformed_width(next(iter(final_widths)), rows, feature_profile)
    if feature_profile is not None:
        numeric, category_caps = feature_profile
        final_width = next(iter(final_widths))
        # For this recipe, each category key is a row-local transform and
        # one-hot width is min(64, distinct keys). Every inner training
        # slice is a subset of the final fit, so width cannot shrink on
        # adding its held-out rows or grow by >1 per row per column.
        expandable = sum(cap > 1 for cap in category_caps)
        omitted_widths = {fold: final_width - width for fold, width in widths.items()}
        if any(not 0 <= gap <= audits[fold]["test_rows"] * expandable
               for fold, gap in omitted_widths.items()):
            _fail("extended-families-v2 preprocessing widths are incompatible across nested training slices.")
        # For each categorical feature choose as many distinct representative
        # keys as the final width (at most 64). Any key can be absent from at
        # most one inner train split because the held-out sets are disjoint.
        # Keys outside the representatives can only reduce observed deficits.
        if sum(omitted_widths.values()) > final_width - numeric:
            _fail("extended-families-v2 preprocessing widths cannot cover the final slice across disjoint holds.")
    full = final["group_balanced_ridge"]
    for summary in ridge_summaries.values():
        # GroupKFold retains whole groups. A training subset cannot contain
        # a group smaller or larger than the full training population's extrema.
        if (summary["min_training_group_size"] < full["min_training_group_size"]
                or summary["max_training_group_size"] > full["max_training_group_size"]):
            _fail("group-balanced Ridge inner group-size extrema exceed the final training population bounds.")
    # With at least two disjoint held-out folds, each full-training group is
    # present in an inner training slice. The envelope must therefore be exact.
    if (min(s["min_training_group_size"] for s in ridge_summaries.values()) != full["min_training_group_size"]
            or max(s["max_training_group_size"] for s in ridge_summaries.values()) != full["max_training_group_size"]):
        _fail("group-balanced Ridge inner extrema do not cover the final training population extrema.")
    # All groups attaining any full-population extremum can be absent
    # only in the one training fold (if any) whose disjoint holdout contains
    # every such group. Envelope equality alone misses repeated omissions.
    for field in ("min_training_group_size", "max_training_group_size"):
        if sum(summary[field] != full[field] for summary in ridge_summaries.values()) > 1:
            _fail("group-balanced Ridge inner fits cannot omit the same global group-size extremum twice.")
    smallest, largest = full["min_training_group_size"], full["max_training_group_size"]
    raised_minimum = next(((f, fit["min_training_group_size"]) for f, fit in ridge_summaries.items()
                           if fit["min_training_group_size"] > smallest), None)
    lowered_maximum = next(((f, fit["max_training_group_size"]) for f, fit in ridge_summaries.items()
                            if fit["max_training_group_size"] < largest), None)
    cross_infeasible = False
    for fold, summary in ridge_summaries.items():
        # Complementary held groups obey the full-population bounds. If a
        # full extremum is absent from training, reserve one held group of
        # that size before bounding the remaining unlabeled held groups.
        required = []
        if summary["min_training_group_size"] > smallest:
            required.append(smallest)
        if summary["max_training_group_size"] < largest:
            required.append(largest)
        free = audits[fold]["test_group_count"] - len(required)
        minimum, maximum = (sum(required) + free * size for size in (smallest, largest))
        held_rows = audits[fold]["test_rows"]
        if free < 0 or not minimum <= held_rows <= maximum:
            _fail("group-balanced Ridge held-out row counts cannot satisfy the declared group-size extrema.")
        # A held group is in every OTHER fold's training roster. Only
        # the unique exceptions above can tighten the global bounds;
        # do not apply a fold's own *training* extrema to its held groups.
        lower = raised_minimum[1] if raised_minimum and raised_minimum[0] != fold else smallest
        upper = lowered_maximum[1] if lowered_maximum and lowered_maximum[0] != fold else largest
        reserved = sum(required)
        if (lower > upper or any(not lower <= size <= upper for size in required)
                or not reserved + free * lower <= held_rows <= reserved + free * upper):
            cross_infeasible = True
    if cross_infeasible:
        _fail("group-balanced Ridge held-out rows cannot satisfy the cross-fold group-size extrema.")


def _extended_details_v2(family, value, rows, groups, seed, params, sizes):
    if family == "group_balanced_ridge":
        _balanced_ridge_details(value, rows, groups, params["alpha"], sizes)
    elif family == "nystroem_ridge":
        _kernel_details(value, rows, seed, params["alpha"])
    elif family == "group_median":
        _median_details(value, rows, groups)
    else:
        _fail("unknown optional family in the extended-families-v2 detail contract.")


def _domain_records(value, config, audits):
    inner = len(audits)
    expected = _domain_candidates(config)
    records = value.get("inner_selection")
    if not isinstance(records, list) or len(records) != len(expected):
        _fail("domain candidate coverage differs from the frozen protocol grid.")
    objective = config.get("selection_objective")
    if objective not in ("mae", "group_mae"):
        _fail("domain selection objective differs.")
    for record, candidate in zip(records, expected):
        record = _object(record)
        if (record.get("candidate") != candidate["name"] or record.get("family") != candidate["family"]
                or not _same_declaration(record.get("params"), candidate["params"])
                or record.get("objective") != objective):
            _fail("domain candidate identity, parameters, order or objective differ.")
        scores = record.get("inner_fold_scores")
        score = record.get("selection_score")
        if (not isinstance(scores, list) or len(scores) != inner
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in scores)
                or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
            _fail("domain MAE scores must be nonnegative finite numbers covering every fold.")
        weight_key = "test_group_count" if objective == "group_mae" else "test_rows"
        total = sum(audit[weight_key] for audit in audits)
        scale = max(scores)
        pooled = 0.0 if scale == 0 else scale * math.fsum(
            (s / scale) * (audit[weight_key] / total) for s, audit in zip(scores, audits))
        # The producer accumulates over all retained rows or whole held
        # groups, not equally over domains. Fold diagnostics are rounded.
        if not math.isfinite(pooled) or not math.isclose(
                score, pooled, rel_tol=1e-10, abs_tol=2 * math.ulp(0.0)):
            _fail("domain selection score differs from its pooled fold scores.")
    winner = min(records, key=lambda r: r["selection_score"])
    if (value.get("selected_candidate") != winner["candidate"]
            or value.get("selected_family") != winner["family"]):
        _fail("domain selected candidate/family differs from declared scores and tie order.")
    if "family_candidates" in value:
        winners = {family: min((r for r in records if r["family"] == family),
                              key=lambda r: r["selection_score"])["candidate"]
                   for family in config["baselines"]}
        if value["family_candidates"] != winners:
            _fail("domain family winners differ from declared scores and tie order.")


def _domain_config(config, expected_groups):
    if config.get("inner_strategy") != "leave_one_domain_out":
        _fail("domain schema requires explicit leave_one_domain_out strategy.")
    domain = config.get("domain")
    if not isinstance(config.get("features"), list) or not _text(domain) or domain in (config.get("target"), config.get("group")) or domain in config["features"]:
        _fail("domain must be separate metadata, not a predictor or target/group.")
    mapping = _object(config.get("group_domains"))
    if len(mapping) != expected_groups or not mapping:
        _fail("domain mapping group coverage differs.")
    def valid(v):
        return (_saved_feature_name(v) and len(v) <= 128 and v == v.strip()
                and not any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in v))
    if any(not _saved_group_identity(g) or not valid(d) for g, d in mapping.items()):
        _fail("invalid domain mapping identity.")
    count = _count(config.get("n_domains"), expected_groups, positive=True)
    if count < 2 or count != len(set(mapping.values())):
        _fail("domain count differs from mapping.")
    fingerprint = config.get("domain_values_sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        _fail("domain fingerprint must be a SHA256 declaration.")
    return mapping


def _domain_selection(value, rows, group_ids, mapping, inner, config, *, group_sizes=None):
    groups = set(group_ids)
    domains = set(mapping[g] for g in groups)
    if type(inner) is not int or inner < 2 or inner != len(domains):
        _fail("domain-dependent inner fold count differs.")
    audits = value.get("inner_folds")
    if not isinstance(audits, list) or len(audits) != inner:
        _fail("domain inner fold coverage differs.")
    canonical_domains = sorted(domains)
    seen, tests = set(), 0
    for fold, audit in enumerate(audits):
        audit = _object(audit)
        train, test = audit.get("train_groups"), audit.get("test_groups")
        if (not isinstance(train, list) or not isinstance(test, list) or
                any(not isinstance(g, str) for g in train + test) or
                len(train) != len(set(train)) or len(test) != len(set(test)) or
                not train or not test or set(train) & set(test) or set(train + test) != groups):
            _fail("inner domain group partition differs.")
        td, vd = sorted(set(mapping[g] for g in train)), sorted(set(mapping[g] for g in test))
        if len(vd) != 1 or set(td) & set(vd) or vd[0] in seen:
            _fail("inner domains overlap or validation domain repeats.")
        if vd[0] != canonical_domains[fold]:
            _fail("inner folds differ from canonical held-domain order.")
        seen.add(vd[0])
        for key, expected in dict(fold=fold, train_domains=td, test_domains=vd,
                train_domain_count=len(td), test_domain_count=1, domain_overlap_count=0,
                train_group_count=len(train), test_group_count=len(test), overlap_count=0).items():
            actual = audit.get(key)
            if type(actual) is not type(expected) or actual != expected:
                _fail("inner domain audit fields differ.")
        tr = _count(audit.get("train_rows"), rows, positive=True)
        te = _count(audit.get("test_rows"), rows, positive=True)
        if tr + te != rows or tr < len(train) or te < len(test):
            _fail("inner domain row partition differs.")
        # Evaluation retains one outer out-of-fold row per original
        # observation; prediction-only replay has no such independent tally.
        if group_sizes is not None and te != sum(group_sizes[group] for group in test):
            _fail("inner domain row counts differ from retained outer group sizes.")
        tests += te
    if seen != domains or tests != rows:
        _fail("domain validation must cover all training rows exactly once by declared counts.")
    _domain_records(value, config, audits)


def _check_package_source_digest(source):
    from .package_source import _CONTRACT, _source_map_digest

    if (not isinstance(source, dict) or source.get("status") != "available"
            or any(source.get(key) != value for key, value in _CONTRACT.items())):
        return  # Absent, unavailable and unknown historical descriptors stay opaque.
    records = source.get("files")
    if (not isinstance(records, dict) or not 1 <= len(records) <= 256
            or any(not _text(name) or len(name) > 256 or not name.endswith(".py")
                   or "\\" in name or any(part in ("", ".", "..") for part in name.split("/"))
                   or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                   for name, digest in records.items())
            or source.get("sha256") != _source_map_digest(records)):
        _fail("recorded package source-map aggregate digest is inconsistent.")


def _check_prediction_digest_declarations(manifest):
    """Check token types only; original input bytes are not retained here."""
    for field in ("training_data_sha256", "new_features_sha256"):
        if field in manifest:
            digest = manifest[field]
            if type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                _fail(f"declared {field} must be exactly 64 lowercase hexadecimal SHA-256 characters.")
    for field in ("source_file_sha256", "prediction_source_file_sha256"):
        if field in manifest:
            digest = manifest[field]
            # The writer permits null and caller-provided mixed-case hex
            # for raw file provenance, unlike its own normalized digests.
            if digest is not None and (
                    type(digest) is not str or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None):
                _fail(f"declared {field} must be null or exactly 64 hexadecimal SHA-256 characters.")


def _metadata(manifest):
    version = manifest.get("schema_version")
    if (manifest.get("mode") != "fit_predict" or "schema_id" in manifest
            or version not in ("1.0", "1.1", "1.2", "1.3", "1.4", "1.5")):
        _fail("only supported regression fit_predict schemas 1.0/1.1/1.2/1.3/1.4/1.5 are accepted.")
    config = _object(manifest.get("config"))
    _check_package_source_digest(manifest.get("package_source"))
    _check_prediction_digest_declarations(manifest)
    if version != "1.5":
        _reject_ridge_v2_markers(manifest)
    if version != "1.4":
        if _DOMAIN_FIELDS & set(config):
            _fail("domain selection requires prediction schema 1.4.")
        _reject_domain_audits(manifest)
    if version == "1.5":
        if manifest.get("protocol") != "group-fit-predict-extended-families-v2":
            _fail("schema 1.5 requires the extended-families-v2 prediction protocol.")
        optional, _ = _extension_families_v2(manifest, config)
    elif version == "1.4":
        if manifest.get("protocol") != "domain-inner-fit-predict-v1":
            _fail("domain prediction protocol differs.")
        optional = _extension_families(manifest, config, allow_empty=True)
        if manifest.get("selected_family") not in config["baselines"]:
            _fail("domain selected family differs.")
    elif version == "1.3":
        if manifest.get("protocol") != "group-fit-predict-extended-families-v1":
            _fail("schema 1.3 requires the extended-family prediction protocol.")
        optional = _extension_families(manifest, config)
        if manifest.get("selected_family") not in config["baselines"]:
            _fail("extended selected-family coverage differs.")
    elif version == "1.2":
        if (manifest.get("protocol") != "group-fit-predict-distinct-v2"
                or config.get("categorical_encoding") != "distinct-v2"):
            _fail("schema 1.2 requires the distinct-v2 prediction protocol.")
    elif "protocol" in manifest or "categorical_encoding" in config:
        _fail("legacy schema must not declare an incompatible encoding protocol.")
    if version not in ("1.3", "1.4", "1.5") and isinstance(config.get("baselines"), list) and any(
            family in config["baselines"] for family in ("nystroem_ridge", "group_median", "group_balanced_ridge")):
        _fail("optional families require the extended prediction schema.")
    n_train = _count(manifest.get("n_training_rows"), MAX_ROWS, positive=True)
    _count(manifest.get("n_training_groups"), n_train, positive=True)
    n_pred = _count(manifest.get("n_predictions"), MAX_ROWS, positive=True)
    if version in ("1.1", "1.2") and "inner_folds" in manifest:
        audits, n_groups = manifest["inner_folds"], manifest["n_training_groups"]
        inner = config.get("inner_splits")
        if type(inner) is not int or not 2 <= inner <= n_groups:
            _fail("prediction inner fold count is missing or invalid.")
        _check_prediction_inner_fold_counts(audits, n_train, n_groups, inner, "prediction")
        _check_greedy_inner_load_bound(audits, "prediction")
        _check_prediction_inner_group_identities(audits, "prediction")
        # Narrow historical artifacts can omit all or part of this receipt.
        # A complete writer declaration can be ranked without loading a fit.
        if ({"inner_selection", "selected_candidate", "selected_family"} <= manifest.keys()
                and {"baselines", "selection_objective"} <= config.keys()):
            ordinary = config["baselines"]
            if (not isinstance(ordinary, list) or not ordinary
                    or any(type(family) is not str or family not in ("dummy", "ridge", "extra_trees")
                           for family in ordinary)
                    or len(set(ordinary)) != len(ordinary)):
                _fail("ordinary selection baseline families are invalid.")
            _check_extended_v1_selected_candidate(manifest, config, receipt_kind="ordinary")
    if version in ("1.3", "1.4", "1.5"):
        inner = _count(config.get("inner_splits"), manifest["n_training_groups"], positive=True)
        if inner < 2:
            _fail("extended kernel requires at least two inner folds.")
        if version == "1.5":
            _extended_selection_v2(manifest, n_train, manifest["n_training_groups"], inner,
                                   config.get("random_state"), config, feature_schema=manifest.get("feature_schema"))
            _check_greedy_inner_load_bound(manifest["inner_folds"], "extended-families-v2 prediction")
        elif optional:
            _optional_selection_metadata(
                manifest, n_train, manifest["n_training_groups"], inner,
                config.get("random_state"), optional,
                width_profile=_width_profile(manifest.get("feature_schema"), None))
        if version == "1.3":
            _check_greedy_inner_load_bound(manifest["inner_folds"], "extended prediction")
            _check_prediction_inner_group_identities(manifest["inner_folds"])
            _check_extended_v1_selected_candidate(manifest, config)
        if version == "1.4":
            mapping = _domain_config(config, manifest["n_training_groups"])
            _domain_selection(manifest, n_train, list(mapping), mapping, inner, config)
    features = manifest.get("feature_schema")
    if not isinstance(features, list) or not 1 <= len(features) <= MAX_FEATURES:
        _fail("feature schema must contain 1 to 100 records.")
    names = []
    for record in features:
        record = _object(record)
        if not _saved_feature_name(record.get("name")) or not _text(record.get("dtype")):
            _fail("feature name/dtype must be nonempty strings without NUL; names require Unicode scalar values.")
        names.append(record["name"])
    if len(set(names)) != len(names) or config.get("features") != names:
        _fail("feature names must be unique and match ordered config.features.")
    # Historical narrow manifests may omit role declarations. When present,
    # they cannot contradict the producer's disjoint column-role contract.
    roles = [config[k] for k in ("target", "group") if k in config]
    if (any(type(role) is not str or role in names for role in roles)
            or len(set(roles)) != len(roles)):
        _fail("declared target and group columns must be distinct from each other and all model features.")
    if version == "1.0":
        if "input_support" in manifest:
            _fail("schema 1.0 does not declare the input-support contract.")
        support_status = "unavailable"
    else:
        _support(manifest.get("input_support"), features, n_train, n_pred)
        support_status = "count_consistency_checked_not_recomputed"
    return version, n_pred, len(names), support_status


def _predictions(raw, n_predictions, *, selected_median=None, selected_dummy_mean=False,
                 exact_bare_integers=False):
    try:
        text = raw.decode("utf-8")
        if "\0" in text:
            _fail("CSV NUL bytes are forbidden.")
        rows = csv.reader(io.StringIO(text, newline=""), strict=True)
        if next(rows, None) != ["row_position", "prediction"]:
            _fail("CSV header must be exactly row_position,prediction.")
        count = 0
        first_dummy_mean = None
        for row in rows:
            if count >= n_predictions or len(row) != 2 or row[0] != str(count):
                _fail("CSV rows must match sequential zero-based positions and declared row count.")
            token = row[1]
            if len(token) > 64 or _DECIMAL.fullmatch(token) is None:
                _fail("CSV predictions must be bounded finite decimal numbers.")
            value = float(token)
            if not math.isfinite(value):
                _fail("CSV predictions must be bounded finite decimal numbers.")
            if value == 0 and any(ch in "123456789" for ch in token.lower().split("e", 1)[0]):
                _fail("nonzero CSV prediction underflows to zero in binary64.")
            exact_integer = int(token) if token.lstrip("+-").isdigit() else None
            model_value = exact_integer if exact_integer is not None else value
            if selected_median is not None and model_value != selected_median:
                _fail("CSV predictions differ from the selected group-median refit constant.")
            if selected_dummy_mean:
                if first_dummy_mean is None:
                    first_dummy_mean = model_value
                elif model_value != first_dummy_mean:
                    _fail("selected Dummy mean predictions must broadcast one constant.")
            # Scoring also preserves integer identity before binary64
            # coercion. Explicit decimal/exponent syntax retains rounding.
            if exact_bare_integers and exact_integer is not None and exact_integer != int(value):
                _fail("a CSV prediction integer is not exactly representable in binary64.")
            count += 1
        if count != n_predictions:
            _fail("CSV row count differs from n_predictions.")
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Prediction bundle schema: invalid bounded UTF-8 CSV.") from exc


def _load_prediction_bundle(run_dir, *, expected_checksums_sha256=None):
    """Check exact hashed bytes and a versioned prediction-metadata subset.

    Limits: 16 KiB checksums, 1 MiB manifest, 4 MiB CSV, 20,000 rows,
    100 features. Extra manifest fields are NOT schema validated. Unlisted
    files are not read or checked. This cannot establish scientific accuracy,
    source authenticity, full schema correctness, or an atomic snapshot.
    """
    if expected_checksums_sha256 is not None and (
            type(expected_checksums_sha256) is not str
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected_checksums_sha256) is None):
        _fail("expected_checksums_sha256 must be null or exactly 64 hexadecimal SHA-256 characters.")
    with _open_run_directory(run_dir) as fd:
        checksum_digest, _, checksum_raw, signature = _read_file(fd, "checksums.json", MAX_CHECKSUM_BYTES, collect=True)
        if expected_checksums_sha256 is not None and checksum_digest != expected_checksums_sha256.lower():
            _fail("checksums.json SHA-256 differs from the independently recorded digest.")
        records = _checksum_records(checksum_raw)
        if set(records) != PREDICTION_FILES:
            _fail("evaluation bundles are not supported by this prediction-only check.")
        _reject_stale_evaluation(fd)
        signatures = {"checksums.json": signature}
        payloads, total = {}, 0
        hashes = {"checksums.json": checksum_digest}
        for name, limit in (("manifest.json", MAX_MANIFEST_BYTES), ("predictions.csv", MAX_PREDICTION_CSV_BYTES)):
            digest, size, raw, signature = _read_file(fd, name, limit, collect=True)
            if digest != records[name]:
                _fail("payload SHA-256 mismatch.")
            signatures[name], payloads[name], hashes[name] = signature, raw, digest
            total += size
        manifest = _manifest(payloads["manifest.json"])
        version, n_pred, n_features, support = _metadata(manifest)
        # Only audit a prediction vector against the declared selected family.
        # Median retains a value; Dummy mean retains no training-label mean.
        selected_median = None
        if version in ("1.3", "1.4", "1.5") and manifest.get("selected_family") == "group_median":
            selected_median = manifest["family_fit_details"]["group_median"]["constant"]
        selected_dummy_mean = (manifest.get("selected_family") == "dummy"
                               and manifest.get("selected_candidate") == "dummy_mean")
        _predictions(payloads["predictions.csv"], n_pred, selected_median=selected_median,
                     selected_dummy_mean=selected_dummy_mean,
                     exact_bare_integers="new_features_sha256" in manifest)
        for name, signature in signatures.items():
            if _signature(os.stat(name, dir_fd=fd, follow_symlinks=False)) != signature:
                _fail("bundle changed during validation; retry with an idle directory.")
        _reject_stale_evaluation(fd)
    if version == "1.5":
        result = PredictionSchemaResult("1.0", version, n_pred, n_features, support, total,
            checked_scope="checksums_prediction_rows_features_support_counts_and_extended_family_declarations",
            unchecked_metadata="training_rows_actual_inner_predictions_and_score_computation_weight_execution_fit_authenticity_and_other_manifest_fields_not_validated")
    else:
        result = PredictionSchemaResult("1.0", version, n_pred, n_features, support, total)
    return result, manifest, payloads["predictions.csv"], hashes


def validate_prediction_bundle_schema(run_dir, *, expected_checksums_sha256=None) -> PredictionSchemaResult:
    """Validate exact saved bytes and bounded metadata; never prove execution.

    Additional extension details are checked for internal count/type consistency,
    not against authentic training data. See the internal loader for byte limits.
    An independently recorded checksums.json digest binds the bundle bytes,
    not the original source or executed fit.
    """
    return _load_prediction_bundle(run_dir, expected_checksums_sha256=expected_checksums_sha256)[0]
