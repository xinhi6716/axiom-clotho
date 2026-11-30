"""Opt-in saved regression metric consistency; never proof of execution."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import heapq
import io
import math
import os
import re

import numpy as np
from sklearn import __version__ as _SKLEARN_VERSION

from .baselines import _lower_group_median
from .data import MAX_FEATURES, validate_groups, validate_seed, validate_source_sha256
from .domain_selection import domain_metadata
from .evaluation import _evaluation_run_key
from .metrics import grouped_metrics, regression_metrics, _checked_arithmetic
from .model import _check_split_position_budget, candidates_for
from .splitting import GroupKFold
from .prediction_schema import (_manifest, _DECIMAL, _optional_selection_metadata, _extension_families,
    _DOMAIN_FIELDS, _domain_config, _domain_selection, _reject_domain_audits, _domain_candidates,
    _same_declaration, _extension_families_v2, _extended_selection_v2, _reject_ridge_v2_markers,
    _EXTENDED_FAMILIES_V2, _GROUP_FIT_AUDIT_V2, _check_package_source_digest,
    _check_extended_v1_selected_candidate, _saved_feature_name)
from .verification import (EVALUATION_FILES, MAX_CHECKSUM_BYTES, MAX_PAYLOAD_BYTES,
                           _checksum_records, _open_run_directory, _read_file, _signature)

REL_TOL = 1e-10
ABS_TOL = 1e-12
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_CSV_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class EvaluationSchemaResult:
    contract_version: str
    schema_version: str
    n_rows: int
    n_groups: int
    n_models: int
    payload_bytes: int
    checked_scope: str = "saved_regression_rows_folds_models_and_metrics"
    unchecked_metadata: str = "inner_selection_features_source_authenticity_and_other_metadata"


def _fail(message):
    raise ValueError("Evaluation bundle consistency: " + message)


def _count(value, maximum, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        _fail("invalid bounded integer count.")
    return value


_NONNEGATIVE_ERROR_METRICS = frozenset({"mae", "rmse", "group_mae", "group_rmse", "worst_group_mae"})


def _compare(actual, expected, *, field=None, strict_error_scale=False):
    """Exact identities/counts/nulls; tolerant finite float64 metric comparison."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            _fail("metric fields or identities differ.")
        for key in expected:
            _compare(actual[key], expected[key], field=key, strict_error_scale=strict_error_scale)
        if "bias" in expected and "mae" in expected:
            # When the retained residuals yield |bias| == MAE to replay
            # precision, their direction is stable, even in tiny units.
            # Keep the normal tolerance for populations with cancellation.
            bias = expected["bias"]
            if abs(bias) == expected["mae"] > 0 and (
                    actual["bias"] == 0 or (actual["bias"] > 0) != (bias > 0)):
                _fail("saved one-sided bias direction disagrees with retained predictions.")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            _fail("metric population differs.")
        for a, e in zip(actual, expected):
            _compare(a, e, strict_error_scale=strict_error_scale)
    elif isinstance(expected, float):
        if type(actual) not in (int, float) or not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            _fail("saved metric differs from retained predictions.")
        if field in _NONNEGATIVE_ERROR_METRICS and (
                actual < 0.0 or (actual == 0.0) != (expected == 0.0)):
            _fail("saved error magnitude sign or zero disagrees with retained predictions.")
        if (strict_error_scale and field in _NONNEGATIVE_ERROR_METRICS and expected > 0
                and not math.isclose(actual, expected, rel_tol=REL_TOL,
                                     abs_tol=min(ABS_TOL, 4 * math.ulp(expected)))):
            _fail("saved positive error magnitude exceeds relative replay tolerance.")
        if field == "r2" and actual > 1.0:
            _fail("saved R2 must not exceed one.")
    elif type(actual) is not type(expected) or actual != expected:
        _fail("count, identity, or null metric differs.")


def _aggregate_saved(y, pred, per_group):
    """Same arithmetic/order as grouped_metrics; only partition discovery differs."""
    overall = regression_metrics(y, pred)
    with _checked_arithmetic():
        overall.update({
            "n_groups": len(per_group),
            "group_mae": float(np.mean([row["mae"] for row in per_group])),
            "group_rmse": float(np.mean([row["rmse"] for row in per_group])),
            "worst_group_mae": float(max(row["mae"] for row in per_group)),
        })
    return overall


def _partitioned_metrics(observed, predicted, group_rows, fold_rows, fold_groups):
    """Stable positional slices preserve reference float64 reduction order."""
    y, pred = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    per_group = [{"group": group, **regression_metrics(y[indexes], pred[indexes])}
                 for group, indexes in group_rows.items()]
    by_group = {row["group"]: row for row in per_group}
    overall = _aggregate_saved(y, pred, per_group)
    per_fold = [{"fold": fold, **_aggregate_saved(y[indexes], pred[indexes],
                 [by_group[group] for group in fold_groups[fold]])}
                for fold, indexes in enumerate(fold_rows)]
    return dict(overall=overall, per_group=per_group, per_fold=per_fold)


def _check_inner_constant_scores(audit, objective, replay_inputs, group_rows, family):
    """Reconstruct a constant predictor and scores without model or features."""
    observed, groups = replay_inputs
    record = next(record for record in audit["inner_selection"] if record["family"] == family)
    use_median = family == "group_median"
    label = "group-median" if use_median else "Dummy mean"
    held_predictions = {}
    group_scores = {}
    for fold, (split, saved) in enumerate(zip(audit["inner_folds"], record["inner_fold_scores"],
                                             strict=True)):
        training = [row for group in split["train_groups"] for row in group_rows[group]]
        if use_median:
            expected, _ = _lower_group_median(observed[training], groups[training])
            if record["inner_fit_details"][fold]["details"]["constant"] != expected:
                _fail("inner group-median constant differs from retained training labels.")
        else:
            # DummyRegressor reduces the original training row order.
            with np.errstate(over="ignore", invalid="ignore"):
                expected = np.average(observed[sorted(training)].reshape(-1, 1), axis=0)[0]
            if not np.isfinite(expected):
                _fail("inner Dummy mean from retained training labels is not finite.")
        # The writer scores inner holdouts in original row order, not group
        # ID order; preserve it for floating-point and encounter-order parity.
        held = sorted(row for group in split["test_groups"] for row in group_rows[group])
        prediction = np.full(len(held), expected, dtype=float)
        scores, per_group = grouped_metrics(observed[held], prediction, groups[held])
        if not math.isclose(saved, scores[objective], rel_tol=REL_TOL, abs_tol=0.0):
            _fail(f"inner {label} fold score differs from retained holdout labels.")
        held_predictions.update((row, expected) for row in held)
        group_scores.update((row["group"], row) for row in per_group)
    held = sorted(held_predictions)
    group_order = dict.fromkeys(groups[held])
    scores = _aggregate_saved(observed[held], [held_predictions[row] for row in held],
                              [group_scores[group] for group in group_order])
    if not math.isclose(record["selection_score"], scores[objective], rel_tol=REL_TOL, abs_tol=0.0):
        _fail(f"inner {label} pooled score differs from retained holdout labels.")


def _has_legacy_constant_scores(audit, family):
    # Some narrow 1.0–1.2 archives contain no complete selection ledger.
    # A score tied to a declared winner and full inner partitions is
    # replayable; missing optional historical evidence stays missing.
    if ("selected_candidate" not in audit or "inner_folds" not in audit
            or not isinstance(audit.get("inner_selection"), list)):
        return False
    return any(isinstance(record, dict) and record.get("family") == family
               and "inner_fold_scores" in record for record in audit["inner_selection"])


def _check_declared_seed_schedule(config, n_folds):
    if "random_state" not in config:
        return None  # Narrow historical receipts may omit the seed.
    try:
        seed = validate_seed(config["random_state"])
        # The final inner seed is the largest in the monotone schedule.
        # Validate the producer's full seed range without relying on RNG replay.
        validate_seed(seed + n_folds)
    except ValueError:
        _fail("declared outer seed cannot produce a valid inner seed schedule.")
    return seed


def _check_greedy_group_loads(group_sizes, saved_loads, *, partition):
    # Largest groups are allocated to a lightest fold. A tie only changes
    # fold identities, not the multiset: every choice removes one occurrence
    # of the same minimum and adds that minimum plus the next group size.
    expected = [0] * len(saved_loads)
    for size in sorted(group_sizes, reverse=True):
        heapq.heapreplace(expected, expected[0] + size)
    if sorted(expected) != sorted(saved_loads):
        _fail(f"{partition} held-out fold loads are impossible for the greedy grouped schedule.")


def _check_seeded_outer_assignment(manifest, config, groups, fold_rows):
    environment = manifest.get("environment")
    if ("random_state" not in config or not isinstance(environment, dict)
            or environment.get("numpy") != np.__version__):
        # Keep byte/semantic validation of historical receipts, without
        # assuming that a different NumPy release used the same RNG draws.
        return
    try:
        seed = validate_seed(config["random_state"])
        _check_split_position_budget(len(groups) * len(fold_rows))
    except ValueError:
        _fail("unsupported seed or split budget for seeded outer fold assignment.")
    for saved_rows, (_, expected_rows) in zip(
            fold_rows, GroupKFold(len(fold_rows), seed).split(groups=groups)):
        if not np.array_equal(saved_rows, expected_rows):
            _fail("retained rows disagree with the seeded outer fold assignment.")


def _valid_selection_score(value):
    return (type(value) in (int, float) and value >= 0
            and (type(value) is int or math.isfinite(value)))


def _check_pooled_inner_score(record, weights):
    if not weights or "inner_fold_scores" not in record:
        return
    scores = record["inner_fold_scores"]
    if (not isinstance(scores, list) or len(scores) != len(weights)
            or not all(_valid_selection_score(value) for value in scores)):
        _fail("pooled inner selection score requires one finite nonnegative score per held-out fold.")
    total = sum(weights)
    scale = max(scores)
    pooled = (0.0 if scale == 0 else scale * math.fsum(
        (value / scale) * (weight / total) for value, weight in zip(scores, weights)))
    score = record["selection_score"]
    # Different reduction orders round each whole-fold mean before pooling;
    # accept small relative differences, but never turn a true zero into a gain.
    if (not math.isfinite(pooled) or (score == 0) != (scale == 0)
            or not math.isclose(score, pooled, rel_tol=REL_TOL, abs_tol=0.0)):
        _fail("pooled inner selection score differs from retained weighted fold scores.")


def _check_standard_candidate_winners(audit, config, baselines):
    if "inner_selection" not in audit:
        # Narrow legacy receipts can omit the whole selection ledger.
        return
    records = audit["inner_selection"]
    candidates = candidates_for(baselines)
    if not isinstance(records, list) or len(records) != len(candidates):
        _fail("standard candidate selection coverage differs from the frozen grid.")
    # The inner group ledger was already reconciled to retained outer rows.
    weight_key = "test_group_count" if config["selection_objective"] == "group_mae" else "test_rows"
    weights = [fold[weight_key] for fold in audit.get("inner_folds", [])]
    for candidate, record in zip(candidates, records):
        if (not isinstance(record, dict)
                or record.get("candidate") != candidate.name or record.get("family") != candidate.family
                or not _same_declaration(record.get("params"), candidate.params)
                or record.get("objective") != config["selection_objective"]):
            _fail("standard candidate selection identity, parameters, order or objective differ.")
        score = record.get("selection_score")
        if not _valid_selection_score(score):
            _fail("standard candidate selection scores must be nonnegative finite numbers.")
        _check_pooled_inner_score(record, weights)
    # min is stable, so equal-score winners follow producer candidate order.
    winner = min(records, key=lambda r: r["selection_score"])
    by_family = {
        family: min((r for r in records if r["family"] == family),
                    key=lambda r: r["selection_score"])["candidate"]
        for family in baselines
    }
    if (audit.get("selected_family") != winner["family"]
            or audit.get("selected_candidate") != winner["candidate"]
            or ("family_candidates" in audit and audit["family_candidates"] != by_family)):
        _fail("standard candidate winners differ from saved scores and candidate tie order.")


def _check_extended_v1_family_winners(audit, baselines):
    if "selected_candidate" not in audit or "family_candidates" not in audit:
        return  # Narrow v1.2 receipts may omit these declarations.
    # The selected-candidate check already reconciles this ordered ledger
    # to the frozen grid. Reconcile every additionally declared refit, not
    # just the globally selected family or optional kernel fit details.
    records = audit["inner_selection"]
    expected = {
        family: min((record for record in records if record["family"] == family),
                    key=lambda record: record["selection_score"])["candidate"]
        for family in baselines
    }
    if audit["family_candidates"] != expected:
        _fail("extended evaluation family winners differ from saved scores and candidate tie order.")


def _check_duplicate_diagnostic_bounds(manifest, observed, groups):
    if "data_diagnostics" not in manifest:
        return
    diagnostic = manifest["data_diagnostics"]
    fields = ("identical_feature_target_rows", "identical_feature_target_rows_across_groups",
              "cross_group_duplicate_patterns")
    if not isinstance(diagnostic, dict) or any(
            type(diagnostic.get(key)) is not int or not 0 <= diagnostic[key] <= len(observed)
            for key in fields):
        _fail("duplicate diagnostics must contain bounded nonnegative integer counts.")
    duplicate_rows, across_rows, across_patterns = (diagnostic[key] for key in fields)
    by_target = defaultdict(Counter)
    for label, group in zip(observed, groups):
        by_target[label][group] += 1
    possible_rows = possible_patterns = possible_within_group_rows = 0
    across_target_populations, across_target_singletons = [], []
    within_group_can_be_odd = total_can_be_odd = False
    for counts in by_target.values():
        singletons = 0
        for count in counts.values():
            if count >= 2:
                possible_within_group_rows += count
                within_group_can_be_odd |= count >= 3
            else:
                singletons += 1
        total = sum(counts.values())
        total_can_be_odd |= total >= 3
        if total >= 2:
            possible_rows += total
        if len(counts) >= 2:
            across_target_populations.append(total)
            if singletons:
                across_target_singletons.append(singletons)
            # Each distinct cross-group feature/target pattern consumes a
            # disjoint pair from different groups with the same target.
            possible_patterns += min(total // 2, total - max(counts.values()))
    # Every cross-group duplicate pattern has exactly one target, so P
    # patterns can draw rows from at most P target populations. Several
    # patterns at one target still cannot consume any row more than once.
    possible_across_rows = sum(sorted(across_target_populations, reverse=True)[:across_patterns])
    # When every retained target has only one or two rows, every
    # duplicate pattern consumes exactly two, whatever its features.
    if (duplicate_rows == 1 or duplicate_rows > possible_rows
            or (duplicate_rows % 2 and not total_can_be_odd)
            or across_rows > min(duplicate_rows, possible_across_rows)
            or (across_rows == 0) != (across_patterns == 0)
            or across_patterns > min(across_rows // 2, possible_patterns)):
        _fail("duplicate diagnostics are impossible for the retained targets and groups.")
    # Removing the cross-group patterns leaves entire same-group patterns.
    # Each has at least two rows of the same label in that one group.
    within_group_rows = duplicate_rows - across_rows
    if (within_group_rows == 1 or within_group_rows > possible_within_group_rows
            or (within_group_rows % 2 and not within_group_can_be_odd)):
        _fail("within-group-only duplicate diagnostics are impossible for the retained targets and groups.")
    # A row alone in its (target, group) cell cannot be duplicated inside
    # its group. Only the at most P distinct targets used by P cross-group
    # patterns can contribute such rows. Non-singleton cells still supply
    # at most their entire population across BOTH reported categories.
    if duplicate_rows > possible_within_group_rows:
        singleton_capacity = sum(sorted(across_target_singletons, reverse=True)[:across_patterns])
        if duplicate_rows - possible_within_group_rows > singleton_capacity:
            _fail("singleton duplicates exceed the retained cross-group pattern budget.")


def _can_replay_dummy_mean(manifest):
    # Only replay the exact binary64 reduction with the producer versions.
    environment = manifest.get("environment")
    return (isinstance(environment, dict)
            and environment.get("numpy") == np.__version__
            and environment.get("scikit_learn") == _SKLEARN_VERSION)


def _check_dummy_fold_predictions(manifest, observed, folds, fold_rows, predictions):
    # All versions' documented unweighted Dummy mean broadcasts one scalar.
    replay_mean = _can_replay_dummy_mean(manifest)
    if replay_mean:
        _check_split_position_budget(len(observed) * len(fold_rows))
        targets = np.asarray(observed, dtype=float)
        held = np.asarray(folds)
    for fold, rows in enumerate(fold_rows):
        saved = predictions[rows[0]]
        if any(predictions[i] != saved for i in rows):
            _fail("Dummy mean predictions are not constant within an outer fold.")
        if replay_mean:
            with np.errstate(over="ignore", invalid="ignore"):
                expected = np.average(targets[held != fold].reshape(-1, 1), axis=0)[0]
            if not np.isfinite(expected) or saved != expected:
                _fail("Dummy mean differs from retained training labels.")


def _check_declared_feature_order(manifest, config, n_rows):
    normalized_roster_required = manifest["schema_version"] == "1.4"
    if "feature_schema" not in manifest:
        # Narrow receipts without a writer run key can lack a roster.
        if normalized_roster_required and "run_key" in manifest:
            _fail("evaluation schema 1.4 requires its ordered normalized feature roster.")
        return
    records = manifest["feature_schema"]
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_FEATURES:
        _fail("ordered feature schema must retain a bounded, nonempty feature roster.")
    names = []
    for record in records:
        name = record.get("name") if isinstance(record, dict) else None
        if not _saved_feature_name(name):
            _fail("ordered feature schema contains an invalid feature identity.")
        if normalized_roster_required:
            dtype = record.get("dtype")
            # The extended v2 writer records normalized, not source, dtypes.
            if type(dtype) is not str or dtype not in ("float64", "object"):
                _fail("evaluation schema 1.4 feature dtype must be a normalized float64 or object declaration.")
        if "missing_count" in record:
            missing = record["missing_count"]
            if type(missing) is not int or not 0 <= missing <= n_rows:
                _fail("feature missing-count declaration exceeds the retained row bounds.")
        names.append(name)
    if len(set(names)) != len(names) or config.get("features") != names:
        _fail("ordered feature schema differs from configured feature identities.")
    roles = [config[key] for key in ("target", "group", "domain") if key in config]
    if (any(type(role) is not str or role in names for role in roles)
            or len(set(roles)) != len(roles)):
        _fail("ordered feature schema and target, group or domain roles must be disjoint.")


def _check_nested_inner_group_ledger(audit, config, outer_training_groups, group_rows):
    if "inner_folds" not in audit:
        return  # Historical narrow receipts may not retain an inner ledger.
    records = audit["inner_folds"]
    message = "inner group ledger disagrees with the retained outer-training partition."
    expected_groups = set(outer_training_groups)
    if (not isinstance(records, list) or type(config.get("inner_splits")) is not int
            or len(records) != config["inner_splits"] or not 2 <= len(records) <= len(expected_groups)):
        _fail(message)
    held_groups = set()
    for fold, record in enumerate(records):
        if not isinstance(record, dict):
            _fail(message)
        train, test = record.get("train_groups"), record.get("test_groups")
        if any(not isinstance(side, list) or not side or any(type(g) is not str for g in side)
               for side in (train, test)):
            _fail(message)
        train_set, test_set = set(train), set(test)
        if (sorted(train_set) != train or sorted(test_set) != test
                or train_set & test_set or train_set | test_set != expected_groups
                or held_groups & test_set):
            _fail(message)
        expected = dict(fold=fold, overlap_count=0, train_group_count=len(train), test_group_count=len(test),
                        train_rows=sum(len(group_rows[g]) for g in train),
                        test_rows=sum(len(group_rows[g]) for g in test))
        if any(type(record.get(field)) is not int or record[field] != value
               for field, value in expected.items()):
            _fail(message)
        held_groups.update(test_set)
    if held_groups != expected_groups:
        _fail(message)



def _check_seeded_inner_assignment(manifest, config, groups, membership, audits):
    environment = manifest.get("environment")
    if ("random_state" not in config or not isinstance(environment, dict)
            or environment.get("numpy") != np.__version__):
        return  # Same compatibility rule as seeded outer replay.
    rows_by_outer_fold = Counter(membership[group] for group in groups)
    enabled = [(fold, audit) for fold, audit in enumerate(audits)
               if "inner_folds" in audit]
    if not enabled:
        return
    message = "retained inner group ledger disagrees with the seeded inner fold assignment."
    try:
        _check_split_position_budget(len(groups) * len(audits) + sum(
            (len(groups) - rows_by_outer_fold[fold]) * len(audit["inner_folds"])
            for fold, audit in enabled))
        seed = validate_seed(config["random_state"])
        for fold, audit in enabled:
            inner_seed = validate_seed(seed + fold + 1)
            # The writer subsets the outer-training rows in original input
            # order. GroupKFold factorizes by first encounter, so sorting or
            # repeating the group roster in a different order is not valid.
            training = np.asarray([group for group in groups if membership[group] != fold], dtype=object)
            inner = audit["inner_folds"]
            splitter = GroupKFold(len(inner), inner_seed)
            for record, (_, held) in zip(inner, splitter.split(groups=training), strict=True):
                if sorted(set(training[held])) != record["test_groups"]:
                    _fail(message)
    except ValueError:
        _fail(message)


def _check(manifest, summary, raw, *, require_run_key=False):
    version = manifest.get("schema_version")
    protocols = {"1.0": "nested-group-kfold-v1", "1.1": "nested-group-kfold-distinct-v2",
                 "1.2": "nested-group-kfold-extended-families-v1", "1.3": "nested-group-outer-domain-inner-v1",
                 "1.4": "nested-group-kfold-extended-families-v2"}
    if not isinstance(version, str) or version not in protocols or manifest.get("protocol") != protocols[version] or "schema_id" in manifest or "schema_id" in summary:
        _fail("only supported regression evaluation schemas/protocols are accepted.")
    # Reconcile this optional writer declaration using only retained bytes.
    # Matching self-reported hashes is not proof of executed source.
    _check_package_source_digest(manifest.get("package_source"))
    if "source_file_sha256" in manifest:
        # This is an optional declaration. Replay neither reads the original
        # source path nor establishes what bytes an earlier writer consumed.
        try:
            validate_source_sha256(manifest["source_file_sha256"], "source_file_sha256")
        except ValueError:
            _fail("declared source_file_sha256 must be null or exactly 64 hexadecimal SHA-256 characters.")
    config = manifest.get("config")
    if not isinstance(config, dict):
        _fail("missing configuration.")
    if version != "1.4":
        _reject_ridge_v2_markers(manifest)
        _reject_ridge_v2_markers(summary)
    if (version == "1.1" and config.get("categorical_encoding") != "distinct-v2") or (version == "1.0" and "categorical_encoding" in config):
        _fail("encoding and protocol differ.")
    if summary.get("schema_version") != version or (version == "1.1" and summary.get("protocol") != protocols[version]) or (version == "1.0" and "protocol" in summary):
        _fail("summary schema/protocol differs.")
    if version != "1.3":
        if _DOMAIN_FIELDS & set(config):
            _fail("domain selection requires evaluation schema 1.3.")
        _reject_domain_audits(manifest)
    if version in ("1.2", "1.3", "1.4"):
        if version == "1.4":
            optional, _ = _extension_families_v2(manifest, config)
        else:
            optional = _extension_families(manifest, config, allow_empty=version == "1.3")
        if summary.get("capabilities") != manifest["capabilities"] or summary.get("protocol") != protocols[version]:
            _fail("extended capability or protocol differs in summary.")
    baselines = config.get("baselines")
    known = (_EXTENDED_FAMILIES_V2 if version == "1.4" else
             ("dummy", "ridge", "extra_trees", "nystroem_ridge", "group_median") if version in ("1.2", "1.3") else
             ("dummy", "ridge", "extra_trees"))
    if not isinstance(baselines, list) or not baselines or any(not isinstance(x, str) or x not in known for x in baselines) or len(set(baselines)) != len(baselines):
        _fail("unsupported or duplicate model family.")
    if version in ("1.0", "1.1", "1.2") and "candidates" in config:
        # Narrow historical artifacts may omit this field. If present, the
        # ordered grid must agree with the frozen recipes, not contradict the
        # separately validated fold scores or their stable tie order.
        expected_grid = _domain_candidates(config)  # The v1 protocols share this grid.
        declared_grid = config["candidates"]
        if (not isinstance(declared_grid, list) or len(declared_grid) != len(expected_grid)
                or any(not _same_declaration(actual, expected)
                       for actual, expected in zip(declared_grid, expected_grid))):
            _fail("configured candidate grid differs from the frozen protocol grid.")
    names = baselines + ["selected"]
    if not isinstance(summary.get("models"), dict) or set(summary["models"]) != set(names):
        _fail("model coverage differs.")
    if config.get("selection_objective") not in ("group_mae", "mae") or summary.get("selection_objective") != config["selection_objective"] or summary.get("primary_entry") != "selected":
        _fail("selection metadata differs.")
    n = _count(manifest.get("n_rows"), 20000, 1)
    ng = _count(manifest.get("n_groups"), n, 2)
    nf = _count(config.get("outer_splits"), ng, 2)
    declared_seed = _check_declared_seed_schedule(config, nf)
    try:
        text = raw.decode("utf-8")
        if "\0" in text:
            _fail("NUL is forbidden in CSV.")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = ["row_position", "group", "outer_fold", "observed"] + ["prediction_" + x for x in names]
        if next(reader, None) != header:
            _fail("prediction columns differ from configured models.")
        groups, folds, observed = [], [], []
        predictions = {name: [] for name in names}
        fold_tokens = {str(f) for f in range(nf)}
        for row in reader:
            if len(groups) >= n or len(row) != len(header) or row[0] != str(len(groups)) or not row[1] or row[2] not in fold_tokens:
                _fail("invalid row identity, group, fold, or width.")
            values = []
            for token in row[3:]:
                if len(token) > 64 or not _DECIMAL.fullmatch(token):
                    _fail("predictions and observations must be finite decimal numbers.")
                value = float(token)
                if not math.isfinite(value):
                    _fail("predictions and observations must be finite decimal numbers.")
                # Bare integer tokens retain exact integer semantics. Decimal
                # and scientific tokens keep the binary64 writer's roundtrip.
                if token.lstrip("+-").isdigit() and int(token) != int(value):
                    _fail("an observed or predicted integer is not exactly representable in binary64.")
                if value == 0.0:
                    mantissa = token.lower().split("e", 1)[0]
                    if any("1" <= digit <= "9" for digit in mantissa):
                        _fail("nonzero prediction or observation underflows to zero in binary64.")
                values.append(value)
            groups.append(row[1]); folds.append(int(row[2])); observed.append(values[0])
            for name, value in zip(names, values[1:]):
                predictions[name].append(value)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Evaluation bundle consistency: invalid UTF-8 CSV.") from exc
    if len(groups) != n or len(set(groups)) != ng or set(folds) != set(range(nf)):
        _fail("row/group/fold coverage differs.")
    # Validate literal text identities before reusing group scores across folds.
    validate_groups(groups, n)
    _check_duplicate_diagnostic_bounds(manifest, observed, groups)
    membership, group_rows = {}, {}
    fold_rows = [[] for _ in range(nf)]
    fold_groups = [[] for _ in range(nf)]
    for position, (group, fold) in enumerate(zip(groups, folds)):
        if group in membership and membership[group] != fold:
            _fail("one group spans multiple held-out folds.")
        if group not in membership:
            group_rows[group] = []
            fold_groups[fold].append(group)
        membership[group] = fold
        group_rows[group].append(position)
        fold_rows[fold].append(position)
    _check_seeded_outer_assignment(manifest, config, groups, fold_rows)
    group_sizes = {group: len(rows) for group, rows in group_rows.items()}
    _check_greedy_group_loads(group_sizes.values(), [len(rows) for rows in fold_rows],
                              partition="outer")
    audits = manifest.get("outer_folds")
    if not isinstance(audits, list) or len(audits) != nf:
        _fail("outer fold audit coverage differs.")
    sorted_groups = sorted(membership)
    replay_inner_dummy = "dummy" in baselines and _can_replay_dummy_mean(manifest)
    legacy_constant_work = n * nf
    if version == "1.4" and ("group_median" in baselines or replay_inner_dummy):
        # Follow the producer's global nested schedule work bound before
        # sorting any retained labels for inner constant-predictor replay.
        inner_limit = _count(config.get("inner_splits"), ng, 2)
        _check_split_position_budget(n * nf + n * (nf - 1) * inner_limit)
    if "group_median" in baselines or replay_inner_dummy:
        replay_inputs = (np.asarray(observed, dtype=float), np.asarray(groups, dtype=object))
    if "group_median" in baselines:
        median_folds = np.asarray(folds, dtype=int)
    if version == "1.3":
        candidates = _domain_candidates(config)
        declared = config.get("candidates")
        if (not isinstance(declared, list) or len(declared) != len(candidates)
                or any(not _same_declaration(a, b) for a, b in zip(declared, candidates))):
            _fail("domain candidate declaration differs from the frozen protocol grid.")
        mapping = _domain_config(config, ng)
        if set(mapping) != set(sorted_groups) or config.get("inner_splits") is not None:
            _fail("domain group coverage or inner_splits declaration differs.")
        # Retained outer rows have canonical original positions and group
        # IDs, so the declared group map determines a unique domain vector.
        # This checks agreement within the bundle, not original source data.
        try:
            derived = domain_metadata([mapping[group] for group in groups], groups)
        except UnicodeError:
            _fail("domain-vector fingerprint requires Unicode scalar domain names.")
        if derived["domain_values_sha256"] != config["domain_values_sha256"]:
            _fail("domain-vector fingerprint differs from retained outer row order.")
        # The normalized training data are absent, so data_sha256 remains
        # a declaration. The historical key must still bind it to this config.
        data_digest = manifest.get("data_sha256")
        if (type(data_digest) is not str or re.fullmatch(r"[0-9a-f]{64}", data_digest) is None
                or manifest.get("run_key") != _evaluation_run_key(data_digest, config)):
            _fail("domain run-key declaration differs from the saved configuration and data fingerprint.")
        inner_counts = config.get("inner_splits_per_outer")
        if not isinstance(inner_counts, list) or len(inner_counts) != nf:
            _fail("domain inner fold schedule coverage differs.")
        if replay_inner_dummy or "group_median" in baselines:
            # Domain folds have an outer-window-dependent count. Charge the
            # exact declared nested schedule before any retained-label replay;
            # the audited partitions below must subsequently prove these counts.
            widths = [_count(count, ng, 2) for count in inner_counts]
            _check_split_position_budget(n * nf + sum(
                (n - len(rows)) * width for rows, width in zip(fold_rows, widths, strict=True)))
    if require_run_key and version != "1.3":
        # Reconcile declarations without rereading original features or labels.
        data_digest = manifest.get("data_sha256")
        if (type(data_digest) is not str or re.fullmatch(r"[0-9a-f]{64}", data_digest) is None
                or manifest.get("run_key") != _evaluation_run_key(data_digest, config)):
            _fail("evaluation run-key declaration differs from the saved configuration and data fingerprint.")
    _check_declared_feature_order(manifest, config, n)
    for fold, audit in enumerate(audits):
        test_groups = sorted(fold_groups[fold])
        # These explicit lists are part of the saved format, not row rescans.
        train_groups = [group for group in sorted_groups if membership[group] != fold]
        test_rows = len(fold_rows[fold])
        expected = dict(fold=fold, train_rows=n-test_rows, test_rows=test_rows,
                        train_group_count=len(train_groups), test_group_count=len(test_groups),
                        overlap_count=0, train_groups=train_groups, test_groups=test_groups)
        if not isinstance(audit, dict):
            _fail("invalid fold audit.")
        if version == "1.4":
            required = _GROUP_FIT_AUDIT_V2 | {"inner_seed", "selected_candidate", "selected_family",
                "family_candidates", "inner_selection", "inner_folds", "family_fit_details"}
            if set(audit) != required:
                _fail("extended-families-v2 outer fold audit fields differ.")
        _compare({key: audit.get(key) for key in expected}, expected)
        if version != "1.3":
            _reject_domain_audits(audit)
        if version in ("1.0", "1.1") and "inner_seed" in audit:
            inner_seed = audit["inner_seed"]
            try:
                validate_seed(inner_seed)
            except ValueError:
                _fail("declared inner seed is outside the supported integer range.")
            if declared_seed is not None and inner_seed != declared_seed + fold + 1:
                _fail("declared inner seed differs from the scheduled fold.")
        if version in ("1.0", "1.1", "1.2"):
            _check_nested_inner_group_ledger(audit, config, train_groups, group_rows)
        if version in ("1.0", "1.1"):
            _check_standard_candidate_winners(audit, config, baselines)
        if version in ("1.2", "1.3", "1.4"):
            inner = _count(inner_counts[fold] if version == "1.3" else config.get("inner_splits"), len(train_groups), 2)
            seed = _count(config.get("random_state"), 2**32 - 1)
            expected_seed = seed + fold + 1
            if type(audit.get("inner_seed")) is not int or audit["inner_seed"] != expected_seed:
                _fail("extended evaluation inner seed differs from the scheduled fold.")
            if version == "1.4":
                _extended_selection_v2(audit, n-test_rows, len(train_groups), inner, expected_seed,
                                       config, group_sizes={g: len(group_rows[g]) for g in train_groups},
                                       feature_schema=manifest.get("feature_schema"), feature_population=n)
            elif optional:
                _optional_selection_metadata(audit, n-test_rows, len(train_groups), inner, expected_seed, optional)
                if version == "1.2":
                    _check_extended_v1_selected_candidate(audit, config)
                    _check_extended_v1_family_winners(audit, baselines)
            if version == "1.3":
                if not isinstance(audit.get("family_candidates"), dict):
                    _fail("domain family winner declaration is missing.")
                _domain_selection(audit, n-test_rows, train_groups, mapping, inner, config,
                                  group_sizes=group_sizes)
        if "group_median" in baselines:
            # The extension audit already validated the finite constant.
            # A group-median refit broadcasts that same scalar to the fold.
            constant = audit["family_fit_details"]["group_median"]["constant"]
            if any(predictions["group_median"][i] != constant for i in fold_rows[fold]):
                _fail("held-out predictions differ from their declared group-median refit constant.")
            # This exact statistic depends only on training labels and
            # group sizes, both retained in the outer evaluation rows.
            train = median_folds != fold
            expected_constant, _ = _lower_group_median(
                replay_inputs[0][train], replay_inputs[1][train])
            if constant != expected_constant:
                _fail("group-median constant differs from retained training labels.")
        inner_constants = []
        if "group_median" in baselines and (version in ("1.3", "1.4")
                                           or _has_legacy_constant_scores(audit, "group_median")):
            inner_constants.append("group_median")
        if replay_inner_dummy and (version in ("1.3", "1.4")
                                   or _has_legacy_constant_scores(audit, "dummy")):
            inner_constants.append("dummy")
        if inner_constants and version in ("1.0", "1.1", "1.2"):
            # As in the producer, charge each nested training/holdout
            # partition once, not once per bounded constant family.
            legacy_constant_work += (n - test_rows) * len(audit["inner_folds"])
            _check_split_position_budget(legacy_constant_work)
        for family in inner_constants:
            _check_inner_constant_scores(
                audit, config["selection_objective"], replay_inputs, group_rows, family)
        # Older narrow artifacts can omit selection metadata. Whenever the
        # family is declared, the selected entry must equal that fold's
        # family refit, not a separate vector with matching scalar metrics.
        if "selected_family" in audit:
            family = audit["selected_family"]
            if type(family) is not str or family not in baselines:
                _fail("selected family is not a declared baseline.")
            if any(predictions["selected"][i] != predictions[family][i] for i in fold_rows[fold]):
                _fail("selected predictions differ from their declared family refit.")
    if "dummy" in baselines:
        _check_dummy_fold_predictions(manifest, observed, folds, fold_rows, predictions["dummy"])
    # Extended v2 also writes seeded GroupKFold receipts. Domain folds
    # use a different protocol and must not be replayed with this splitter.
    if version in ("1.0", "1.1", "1.2", "1.4"):
        _check_seeded_inner_assignment(manifest, config, groups, membership, audits)
        for audit in audits:
            if "inner_folds" in audit:  # Narrow historical receipts can omit the ledger.
                _check_greedy_group_loads((group_sizes[g] for g in audit["train_groups"]),
                                          [record["test_rows"] for record in audit["inner_folds"]],
                                          partition="inner")

    environment = manifest.get("environment")
    strict_error_scale = (version == "1.4" and isinstance(environment, dict)
                          and environment.get("numpy") == np.__version__)
    for name in names:
        _compare(summary["models"][name], _partitioned_metrics(
            observed, predictions[name], group_rows, fold_rows, fold_groups),
            strict_error_scale=strict_error_scale)
    return version, n, ng, len(names)


def validate_evaluation_bundle(run_dir, *, require_run_key=False, expected_checksums_sha256=None) -> EvaluationSchemaResult:
    """Check saved regression folds and metrics without fitting, reading source or writing.

    Opt in to require a consistent declared run key for all schemas. The
    default checks it only for domain schema 1.3, as historically required.
    A matching declaration does not authenticate the original data.
    Supply an independently recorded SHA-256 of checksums.json to bind the
    exact retained bundle bytes; this does not attest to source or fitting.
    """
    if type(require_run_key) is not bool:
        raise ValueError("require_run_key must be a boolean.")
    trusted = validate_source_sha256(expected_checksums_sha256, "expected_checksums_sha256")
    with _open_run_directory(run_dir) as fd:
        digest, _, raw, signature = _read_file(fd, "checksums.json", MAX_CHECKSUM_BYTES, collect=True)
        if trusted is not None and digest != trusted.lower():
            _fail("checksums.json SHA-256 differs from the independently recorded digest.")
        records = _checksum_records(raw)
        if set(records) != EVALUATION_FILES:
            _fail("requires an evaluation bundle.")
        signatures = {"checksums.json": signature}
        payloads, total = {}, 0
        for name, limit in (("manifest.json", MAX_JSON_BYTES), ("summary.json", MAX_JSON_BYTES), ("predictions.csv", MAX_CSV_BYTES), ("report.html", MAX_PAYLOAD_BYTES)):
            digest, size, raw, signature = _read_file(fd, name, limit, collect=name != "report.html")
            if digest != records[name]:
                _fail("payload SHA-256 mismatch.")
            signatures[name], payloads[name] = signature, raw
            total += size
        version, n, ng, models = _check(_manifest(payloads["manifest.json"]), _manifest(payloads["summary.json"]), payloads["predictions.csv"],
                                        require_run_key=require_run_key)
        for name, signature in signatures.items():
            if _signature(os.stat(name, dir_fd=fd, follow_symlinks=False)) != signature:
                _fail("bundle changed during validation; retry an idle directory.")
    if version == "1.4":
        return EvaluationSchemaResult("1.0", version, n, ng, models, total,
            checked_scope="saved_regression_rows_folds_models_metrics_and_extended_family_declarations",
            unchecked_metadata="features_actual_inner_predictions_and_score_computation_weight_execution_fit_source_authenticity_and_other_metadata")
    return EvaluationSchemaResult("1.0", version, n, ng, models, total)
