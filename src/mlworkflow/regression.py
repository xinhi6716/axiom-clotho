"""Explicit measurement/endpoint joins, grouped ML, and separate saved scoring.

Contracts, preparation and scoring are stdlib-only. The existing groupbench ML
implementation is imported only by plan/run; the existing scorecard computes
saved metrics. No target inference, automatic grouping or hidden fitting.
"""
import html
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path
import re
import tempfile

from .components import RESOURCE_ROOT, verify_components
from .contracts import (FEATURES, FEATURE_FILES, INVENTORIES, WorkflowError, begin_bundle,
                        check_fresh_output, csv_bytes, finish_bundle, identifier,
                        json_bytes, keyed, load_bundle, number, parse_csv,
                        parse_json, protect_output, read_regular, sha, validate_config,
                        write_bundle, write_new)

RAW_FILES = ("manifest.csv", "conditions.csv", "iv_sweeps.csv")
FEATURE_COLUMNS = ("batch", "wafer", "device", "condition", "split_group", "read_voltage_V", "cycle_count", "ratio_below_one_cycle_count", *FEATURES)
COHORT_COLUMNS = ("device", "partition", "group", "batch", "wafer")
_PREPARATION_SOURCES = frozenset((*RAW_FILES, "partitions.csv", "training_targets.csv", "config.json"))
_ENDPOINT_JOIN = "exact device IDs; training partition only; no labels derived or filled"
LIMITATIONS = [
    "Caller-declared endpoint meaning, units, feature timing and physical identities are not scientifically verified.",
    "Group disjointness checks exact supplied identities only; aliases and unrecorded dependence may remain.",
    "Measurement cycles are aggregated within physical device; v1 does not treat cycles or conditions as independent rows.",
    "Nested training-group comparison evaluates the selection procedure. Do not use its outer leaderboard as another tuning layer.",
    "Future predictions are not evaluation or uncertainty intervals; later exact-cohort scoring is descriptive only.",
    "Checksums detect byte changes, not authenticity, historical blinding, independence, causal validity or model usefulness.",
    "Local bundles include physical IDs, targets and predictions. Review before sharing.",
]


def _load_component(name, relative):
    verify_components()
    spec = importlib.util.spec_from_file_location(name, RESOURCE_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_feature_schema(schema):
    expected_units = dict(zip(FEATURES, ("ohm", "ohm", "dimensionless")))
    if (not isinstance(schema, dict)
            or type(schema.get("schema_version")) is not int or schema["schema_version"] != 1
            or schema.get("row_key") != ["device"] or schema.get("target_columns") != []
            or schema.get("model_feature_allowlist") != list(FEATURES)
            or schema.get("feature_units") != expected_units):
        raise WorkflowError("unsupported measurement feature schema: expected v1 device keys, fixed units and allowlist")


def _check_groups(cohort, config):
    for row in cohort:
        for key in ("device", "group", "batch", "wafer"):
            identifier(row[key])
        if row["partition"] not in ("train", "predict") or row["group"] != row[config["group_by"]]:
            raise WorkflowError("partition or declared grouping boundary is inconsistent")
    wafers = {}
    for row in cohort:
        if wafers.setdefault(row["wafer"], row["batch"]) != row["batch"]:
            raise WorkflowError("one globally declared wafer identity maps to multiple batches")
    train = {r["group"] for r in cohort if r["partition"] == "train"}
    future = {r["group"] for r in cohort if r["partition"] == "predict"}
    if not train or not future or train & future:
        raise WorkflowError("training and prediction cohorts must both exist with disjoint declared groups")
    if len(train) < max(config["outer_splits"], config["inner_splits"] + 1):
        raise WorkflowError("too few training groups for the requested nested comparison; do not split repeated devices")


def prepare(input_dir, partitions_csv, training_targets_csv, config_json, output_dir):
    """Use exact device joins; no future outcome path is accepted or opened."""
    protect_output(output_dir, input_dir)
    from .adapters import is_v2_config
    config_raw = read_regular(config_json)
    declared_config = parse_json(config_raw)
    if is_v2_config(declared_config):
        from .adapters.fet_transfer import _prepare_from_config_snapshot
        return _prepare_from_config_snapshot(
            input_dir, partitions_csv, training_targets_csv, config_raw, output_dir)
    raw = {name: read_regular(Path(input_dir) / name) for name in RAW_FILES}
    partition_raw, target_raw = map(read_regular, (partitions_csv, training_targets_csv))
    config = validate_config(declared_config)
    partitions = keyed(parse_csv(partition_raw, ("device", "partition")))
    targets = keyed(parse_csv(target_raw, ("device", "target")))
    extractor = _load_component("_workflow_measurement_extractor", "semiconductor/examples/measurement-to-features/build_features.py")
    # Snapshot once: both existing extraction and recorded hashes use these bytes.
    with tempfile.TemporaryDirectory(prefix="clotho-measurements-") as directory:
        for name, data in raw.items():
            write_new(Path(directory) / name, data)
        try:
            features = extractor.build(directory, max_bracket_span_V=config["max_bracket_span_V"], assumptions_accepted=True)
        except extractor.InputError:
            raise WorkflowError("measurement extraction rejected the declared acquisitions; inspect the original input contract") from None
    feature_rows = keyed(parse_csv(features["features.csv"].encode(), FEATURE_COLUMNS))
    _check_feature_schema(parse_json(features["feature_schema.json"].encode()))
    if set(partitions) != set(feature_rows):
        raise WorkflowError("partition IDs must match every extracted device exactly; no rows were dropped or guessed")
    cohort = []
    for device, row in sorted(feature_rows.items()):
        cohort.append({"device": device, "partition": partitions[device]["partition"],
                       "group": row[config["group_by"]], "batch": row["batch"], "wafer": row["wafer"]})
    _check_groups(cohort, config)
    train_ids = {r["device"] for r in cohort if r["partition"] == "train"}
    if set(targets) != train_ids:
        raise WorkflowError("training endpoints must match training devices exactly; prediction-device labels are forbidden here")
    training, future = [], []
    for row in cohort:
        record = {"device": row["device"], "group": row["group"],
                  **{name: feature_rows[row["device"]][name] for name in config["features"]}}
        for name in config["features"]:
            number(record[name])
        if row["partition"] == "train":
            record["target"] = targets[row["device"]]["target"]
            number(record["target"])
            training.append(record)
        else:
            future.append(record)
    provenance = {"schema_version": "measurement-join-v1", "input_sha256": {
        **{name: sha(data) for name, data in raw.items()}, "partitions.csv": sha(partition_raw),
        "training_targets.csv": sha(target_raw), "config.json": sha(config_raw)},
        "training_rows": len(training), "prediction_rows": len(future), "feature_row_unit": "device",
        "endpoint_join": _ENDPOINT_JOIN,
        "caller_prediction_outcomes_opened": False, "limitations": LIMITATIONS}
    payloads = {"features/" + name: text.encode() for name, text in features.items()}
    payloads.update({"training.csv": csv_bytes(("device", "group", "target", *config["features"]), training),
                     "future.csv": csv_bytes(("device", "group", *config["features"]), future),
                     "cohort.csv": csv_bytes(COHORT_COLUMNS, cohort), "config.json": json_bytes(config),
                     "provenance.json": json_bytes(provenance)})
    write_bundle(output_dir, "prepared", payloads)
    return provenance


def _check_preparation_provenance(provenance, n_train, n_future):
    # Saved hashes declare the original input bytes; these raw files are
    # not all retained and cannot be reconstructed by the prepared reader.
    if not isinstance(provenance, dict):
        raise WorkflowError("saved preparation provenance is malformed")
    sources = provenance.get("input_sha256")
    counts = (provenance.get("training_rows"), provenance.get("prediction_rows"))
    if (provenance.get("schema_version") != "measurement-join-v1"
            or provenance.get("caller_prediction_outcomes_opened") is not False
            or provenance.get("feature_row_unit") != "device"
            or provenance.get("endpoint_join") != _ENDPOINT_JOIN
            or any(type(value) is not int for value in counts)
            or counts != (n_train, n_future)
            or not isinstance(sources, dict) or sources.keys() != _PREPARATION_SOURCES
            or any(type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in sources.values())):
        raise WorkflowError("saved preparation provenance is inconsistent with the v1 device join")


def _check_readpoint_policy(config, feature_provenance, report):
    # The inputs are not retained here. Compare the exact declaration to
    # the extractor record before checking its binary64 summary in the report.
    declaration = config["max_bracket_span_V"]
    parameters = feature_provenance.get("parameters")
    if (not isinstance(parameters, dict)
            or parameters.get("max_bracket_span_V_input") != declaration
            or parameters.get("input_voltage_unit") != "V"
            or parameters.get("input_current_unit") != "A"
            or parameters.get("measurement_assumptions_declared") is not True
            or not isinstance(report, dict)
            or type(report.get("schema_version")) is not int or report["schema_version"] != 1
            or report.get("tool") != "iv-readpoint"
            or type(report.get("max_bracket_span_V")) not in (int, float)
            or report["max_bracket_span_V"] != number(declaration)):
        raise WorkflowError("saved RRAM readpoint policy conflicts with its extraction records")


def _check_feature_aggregates(originals, windows):
    # Reconcile the duplicated aggregates using retained, valid cycle pairs.
    # This does not establish the raw acquisition's authenticity.
    mismatch = "saved RRAM feature aggregates differ from retained device-cycle pairs"
    if not isinstance(windows, dict) or not isinstance(windows.get("pairs"), list):
        raise WorkflowError(mismatch)
    inconsistent_ratio = "saved RRAM cycle ratio differs from its retained HRS and LRS resistances"
    observed = {device: [] for device in originals}
    seen = set()
    for pair in windows["pairs"]:
        try:
            device, cycle = pair["device"], pair["cycle"]
            hrs, lrs = pair["hrs"], pair["lrs"]
            values = (hrs["resistance_ohm"], lrs["resistance_ohm"], pair["resistance_ratio"])
            if (not isinstance(device, str) or device not in originals
                    or not isinstance(cycle, str) or (device, cycle) in seen
                    or pair["status"] != "valid"
                    or hrs["read_condition"] != originals[device]["condition"]
                    or lrs["read_condition"] != originals[device]["condition"]
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                           for v in values)
                    or pair["ratio_below_one"] is not (values[2] < 1)):
                raise WorkflowError(mismatch)
        except (KeyError, TypeError, OverflowError):
            raise WorkflowError(mismatch) from None
        # The pinned paired-window writer divides these same binary64
        # resistance values before exporting them losslessly to JSON.
        # Agreement among duplicated ratios and their medians is not enough.
        if values[2] != float(values[0]) / float(values[1]):
            raise WorkflowError(inconsistent_ratio)
        seen.add((device, cycle))
        observed[device].append(values)

    def median(values):
        values = sorted(values)
        half = len(values) // 2
        if len(values) % 2:
            return float(values[half])
        return float((Fraction(values[half - 1]) + Fraction(values[half])) / 2)

    for device, pairs in observed.items():
        row = originals[device]
        if (not pairs or row["cycle_count"] != str(len(pairs))
                or row["ratio_below_one_cycle_count"] != str(sum(v[2] < 1 for v in pairs))
                or any(row[key] != repr(median(values))
                       for key, values in zip(FEATURES, zip(*pairs)))):
            raise WorkflowError(mismatch)


def _prepared(path):
    from .adapters import is_v2_bundle
    if is_v2_bundle(path):
        from .adapters.fet_transfer import prepared
        return prepared(path)
    payloads, receipt_sha = load_bundle(path, "prepared")
    config = validate_config(parse_json(payloads["config.json"]))
    _check_feature_schema(parse_json(payloads["features/feature_schema.json"]))
    cohort = parse_csv(payloads["cohort.csv"], COHORT_COLUMNS)
    by_id = keyed(cohort)
    # Preparation uses sorted device IDs, so a rehashed reorder cannot
    # redefine the row positions consumed by grouped splitting or prediction.
    if list(by_id) != sorted(by_id):
        raise WorkflowError("saved prepared cohort differs from canonical device order")
    _check_groups(cohort, config)
    training = parse_csv(payloads["training.csv"], ("device", "group", "target", *config["features"]))
    future = parse_csv(payloads["future.csv"], ("device", "group", *config["features"]))
    originals = keyed(parse_csv(payloads["features/features.csv"], FEATURE_COLUMNS))
    if set(originals) != set(by_id):
        raise WorkflowError("saved feature and cohort device sets differ")
    for rows, partition in ((training, "train"), (future, "predict")):
        model_devices = keyed(rows)
        expected = [r["device"] for r in cohort if r["partition"] == partition]
        if model_devices.keys() != set(expected):
            raise WorkflowError("saved model input IDs do not match their declared partition")
        if list(model_devices) != expected:
            raise WorkflowError("saved model input differs from canonical device order within its partition")
        for row in rows:
            meta, original = by_id[row["device"]], originals[row["device"]]
            if (row["group"] != meta["group"] or meta["batch"] != original["batch"] or meta["wafer"] != original["wafer"]):
                raise WorkflowError("saved physical grouping metadata is inconsistent")
            for name in config["features"]:
                if row[name] != original[name]:
                    raise WorkflowError("saved model features differ from the measurement export")
                number(row[name])
            if partition == "train":
                number(row["target"])
    join_provenance = parse_json(payloads["provenance.json"])
    _check_preparation_provenance(join_provenance, len(training), len(future))
    feature_provenance = parse_json(payloads["features/provenance.json"])
    expected_raw_hashes = {name: join_provenance["input_sha256"][name] for name in RAW_FILES}
    if (not isinstance(feature_provenance, dict)
            or feature_provenance.get("inputs_sha256") != expected_raw_hashes):
        raise WorkflowError("saved RRAM feature source declarations differ from preparation provenance")
    _check_readpoint_policy(config, feature_provenance, parse_json(payloads["features/iv_readpoints.json"]))
    _check_feature_aggregates(originals, parse_json(payloads["features/rram_windows.json"]))
    return config, training, future, payloads, receipt_sha


def _plans(prepared_dir, *, enforce_budget=True, expected_prepared_receipt_sha256=None):
    expected = expected_prepared_receipt_sha256
    if expected is not None and (type(expected) is not str or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None):
        raise WorkflowError("expected prepared receipt SHA-256 must have exactly 64 hexadecimal characters")
    config, train, future, payloads, receipt_sha = _prepared(prepared_dir)
    # The verified prepared loader already returns the digest of the exact
    # receipt used for these in-memory payloads. Do not reread the pathname.
    if expected is not None and receipt_sha != expected.lower():
        raise WorkflowError("prepared receipt SHA-256 differs from the expected plan; no fitting was performed")
    # This is the sole transition to the existing ML stack.
    import pandas as pd
    from groupbench import plan_benchmark, plan_prediction
    frame = pd.DataFrame([{**r, "target": number(r["target"]), **{f: number(r[f]) for f in config["features"]}} for r in train])
    new = pd.DataFrame([{f: number(r[f]) for f in config["features"]} for r in future])
    options = dict(target="target", group="group", features=config["features"], inner_splits=config["inner_splits"],
                   random_state=config["seed"], baselines=config["baselines"], objective=config["objective"],
                   source_sha256=sha(payloads["training.csv"]))
    try:
        comparison = plan_benchmark(frame, outer_splits=config["outer_splits"], **options)
        prediction = plan_prediction(frame, new, prediction_source_sha256=sha(payloads["future.csv"]), **options)
    except ValueError:
        raise WorkflowError("the exact grouped plan is infeasible; inspect group counts, split choices and numeric units") from None
    total = comparison["fit_budget"]["total_fits"] + prediction["fit_budget"]["total_fits"]
    # Only the explicit read-only summary inspects an over-budget schedule.
    # Default planning and both execution adapters retain the original guard.
    if enforce_budget is not False and total > config["max_fits"]:
        raise WorkflowError("planned pipeline fits exceed the explicitly declared max_fits; no fitting was performed")
    plan = {"schema_version": "measurement-execution-plan-v2" if config["schema_version"] == "measurement-regression-v2" else "measurement-execution-plan-v1", "fits_performed": 0,
            "total_planned_fits": total, "max_fits": config["max_fits"], "comparison": comparison,
            "prediction": prediction, "prepared_receipt_sha256": receipt_sha}
    return config, train, future, payloads, receipt_sha, frame, new, options, plan


def plan(prepared_dir):
    return _plans(prepared_dir)[-1]


def budget_summary(prepared_dir):
    """Inspect actual scheduled fit counts, without raising the cap or fitting.

    Unlike the default plan, this opt-in report is available above max_fits.
    It does not relax bundle, configuration, schema or grouped-split validation.
    """
    planned = _plans(prepared_dir, enforce_budget=False)[-1]
    return {
        "schema_version": "measurement-fit-budget-summary-v1",
        "unit": "pipeline.fit calls",
        "fits_performed": 0,
        "comparison_fits": planned["comparison"]["fit_budget"]["total_fits"],
        "prediction_fits": planned["prediction"]["fit_budget"]["total_fits"],
        "total_planned_fits": planned["total_planned_fits"],
        "max_fits": planned["max_fits"],
        "within_budget": planned["total_planned_fits"] <= planned["max_fits"],
        "limitations": [
            "Counts describe intended pipeline.fit calls if execution succeeds; each includes preprocessing and one estimator. Internal estimator operations and individual trees are not counted separately.",
            "Counts are not CPU time, elapsed time, memory estimates or a hard resource budget.",
            "Read-only inspection does not raise max_fits or authorize fitting. Default plan and run still reject a schedule above the declared cap.",
            "Passing the fit-count limit does not establish training success, leakage absence or scientific validity.",
        ],
    }


def _report(title, config, paragraphs, links, limitations=None):
    esc = html.escape
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            "<title>Axiom Clotho — " + esc(title) + "</title><style>"
            "body{max-width:1000px;margin:0 auto;padding:2.5rem 1.5rem;background:#F5F1E7;color:#29271F;font:17px/1.7 system-ui,sans-serif}"
            "h1,h2{font-family:Georgia,'DejaVu Serif',serif;font-weight:400;line-height:1.18;overflow-wrap:anywhere}h1{font-size:clamp(2rem,5vw,3rem);letter-spacing:-.03em;margin:.8rem 0 1.2rem}h2{font-size:1.6rem}a{color:#856021;text-underline-offset:4px}code{overflow-wrap:anywhere}"
            "header{border-top:1px solid #C8BDA7;border-bottom:3px double #856021;padding:1.5rem 0 1.2rem;margin-bottom:2rem}header small{letter-spacing:.08em}header p{overflow-wrap:anywhere}section{background:#FBF8F0;border:1px solid #C8BDA7;border-radius:0;padding:1.5rem;margin:2rem 0}small{color:#625D4E}li{margin:.65rem 0}a:focus-visible{outline:3px solid #856021;outline-offset:4px}"
            "@media(max-width:600px){body{padding:1.25rem 1rem}section{padding:1.25rem 1rem}ul{padding-left:1.25rem}}"
            "@media(prefers-color-scheme:dark){body{background:#0B1519;color:#F1E8D5}a{color:#D4B77B}small{color:#B9B7AA}header{border-color:#D4B77B}section{background:#122025;border-color:#435052}a:focus-visible{outline-color:#D4B77B}}"
            "@media print{body,section{background:white;color:#29271F}a,small{color:#29271F}section{break-inside:avoid}}"
            "</style><header><small>Axiom Clotho · Moirai · local regression beta</small><h1>" + esc(title) + "</h1>"
            "<p>Endpoint: <strong>" + esc(config["endpoint_name"]) + "</strong> · units: " + esc(config["target_unit"]) + " · grouping: " + esc(config["group_by"]) + "</p></header><main>"
            + "".join("<p>" + esc(p) + "</p>" for p in paragraphs)
            + "<section><h2>Inspect the saved evidence</h2><ul>"
            + "".join("<li><a href='" + esc(url, quote=True) + "'>" + esc(label) + "</a></li>" for url, label in links)
            + "</ul></section><section><h2>What this does not establish</h2><ul>"
            + "".join("<li>" + esc(line) + "</li>" for line in (LIMITATIONS if limitations is None else limitations))
            + "</ul></section></main></html>\n").encode()


def run(prepared_dir, output_dir, *, expected_prepared_receipt_sha256=None):
    """Fit against the validated prepared snapshot, optionally pinned to a full plan's input digest."""
    protect_output(output_dir, prepared_dir)
    from .adapters import is_v2_config
    state = _plans(prepared_dir, expected_prepared_receipt_sha256=expected_prepared_receipt_sha256)
    if is_v2_config(state[0]):
        from .adapters.fet_transfer import _run_from_plan
        return _run_from_plan(state, output_dir)
    config, train, future, payloads, receipt_sha, frame, new, options, planned = state
    from groupbench import benchmark, fit_predict
    try:
        comparison = benchmark(frame, outer_splits=config["outer_splits"], **options)
        prediction = fit_predict(frame, new, prediction_source_sha256=sha(payloads["future.csv"]), **options)
    except (ValueError, FloatingPointError, OverflowError):
        raise WorkflowError("model comparison or prediction failed; no complete run was produced; inspect numeric units and the plan") from None
    if len(prediction.predictions) != len(future):
        raise WorkflowError("prediction row count changed")
    engine_rows = prediction.predictions
    if ("row_position" not in engine_rows or engine_rows["row_position"].dtype.kind not in "iu"
            or engine_rows["row_position"].tolist() != list(range(len(future)))):
        raise WorkflowError("calculator prediction row positions differ from the canonical future cohort order")
    predictions = [{"device": row["device"], "group": row["group"], "prediction": repr(float(value))}
                   for row, value in zip(future, engine_rows["prediction"])]
    for row in predictions:
        number(row["prediction"])
    metadata = {"schema_version": "measurement-regression-run-v1", "config": config,
                "prepared_receipt_sha256": receipt_sha, "prepared_files_sha256": {n: sha(b) for n, b in sorted(payloads.items())},
                "training_rows": len(train), "future_cohort": [{"device": r["device"], "group": r["group"]} for r in future],
                "training_groups": sorted({r["group"] for r in train}), "plan": planned,
                "caller_prediction_outcomes_opened": False, "limitations": LIMITATIONS}
    output = begin_bundle(output_dir)
    comparison.write(output / "comparison")
    prediction.write(output / "prediction")
    write_new(output / "prediction_rows.csv", csv_bytes(("device", "group", "prediction"), predictions))
    write_new(output / "run.json", json_bytes(metadata))
    write_new(output / "report.html", _report("Comparison and target-free predictions", config,
        [f"Completed nested comparison on {len(train)} training devices and refit prediction for {len(future)} separately held-out devices.",
         "No caller-supplied prediction-cohort outcomes were accepted or opened. Supply later endpoints only to the separate score command.",
         "Read the training-group comparison before interpreting prediction values. They are not an evaluation of the future cohort."],
        [("comparison/report.html", "Nested grouped model comparison"), ("prediction_rows.csv", "Device-keyed target-free predictions"),
         ("prediction/manifest.json", "Refit selection and input-support record"), ("run.json", "Configuration and exact no-fit plan"), ("COMPLETE.json", "Completion and byte checksums")]))
    finish_bundle(output, "run")
    return metadata


def _check_saved_prediction_provenance(payloads, metadata, hashes, n_predictions):
    # Outer receipt integrity is not evidence that the nested calculator
    # output came from these prepared inputs. Bind its redundant declarations
    # before opening later outcomes; this is not an authenticity signature.
    names = ("manifest.json", "predictions.csv")
    nested = {name: payloads[f"prediction/{name}"] for name in names}
    receipt = parse_json(payloads["prediction/checksums.json"])
    manifest = parse_json(nested["manifest.json"])
    counts = {"n_training_rows": metadata["training_rows"],
              "n_training_groups": len(metadata["training_groups"]),
              "n_predictions": n_predictions}
    if (receipt != {"algorithm": "sha256", "files": {n: sha(b) for n, b in nested.items()}}
            or not isinstance(manifest, dict)
            or manifest.get("mode") != "fit_predict"
            or manifest.get("source_file_sha256") != hashes["training.csv"]
            or manifest.get("prediction_source_file_sha256") != hashes["future.csv"]
            or any(type(manifest.get(key)) is not int or manifest[key] != value
                   for key, value in counts.items())):
        raise WorkflowError("saved calculator prediction provenance conflicts with the run bundle")


def score(run_dir, outcomes_csv, output_dir):
    """Use already saved predictions; do not load ML, train, select, or refit."""
    protect_output(output_dir, run_dir)
    from .adapters import is_v2_bundle
    if is_v2_bundle(run_dir):
        from .adapters.fet_transfer import score as score_fet
        return score_fet(run_dir, outcomes_csv, output_dir)
    payloads, receipt_sha = load_bundle(run_dir, "run")
    metadata = parse_json(payloads["run.json"])
    try:
        required = {"schema_version", "config", "prepared_receipt_sha256", "prepared_files_sha256", "training_rows", "future_cohort", "training_groups", "plan", "caller_prediction_outcomes_opened", "limitations"}
        if not isinstance(metadata, dict) or set(metadata) != required:
            raise WorkflowError("saved run metadata does not match the fixed v1 schema")
        config = validate_config(metadata["config"])
        if metadata["schema_version"] != "measurement-regression-run-v1" or metadata["caller_prediction_outcomes_opened"] is not False:
            raise WorkflowError("saved run metadata is inconsistent")
        groups = metadata["training_groups"]
        if (not isinstance(groups, list) or not groups or any(not isinstance(g, str) for g in groups)
                or len(groups) != len(set(groups)) or type(metadata["training_rows"]) is not int
                or not len(groups) <= metadata["training_rows"] <= 10000):
            raise WorkflowError("saved training group metadata is malformed")
        for group in groups:
            identifier(group)
        hashes = metadata["prepared_files_sha256"]
        if (not isinstance(hashes, dict) or set(hashes) != INVENTORIES["prepared"]
                or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h)
                       for h in [metadata["prepared_receipt_sha256"], *hashes.values()])):
            raise WorkflowError("saved preparation provenance is malformed")
        rows = parse_csv(payloads["prediction_rows.csv"], ("device", "group", "prediction"))
        predictions = keyed(rows)
        # Prepare fixes the device order used by the calculator's row
        # positions. A reordered identity map cannot rebind those positions.
        if list(predictions) != sorted(predictions):
            raise WorkflowError("saved predictions differ from canonical future cohort order")
        expected = [{"device": r["device"], "group": identifier(r["group"])} for r in rows]
        if metadata["future_cohort"] != expected or {r["group"] for r in rows} & set(groups):
            raise WorkflowError("saved prediction identities or group boundary are inconsistent")
        # Per-device grouping has an exact identity rule. Merely matching
        # a rehashed cohort list does not make pooled group aliases valid.
        if config["group_by"] == "device" and (
                len(groups) != metadata["training_rows"]
                or any(row["group"] != row["device"] for row in rows)):
            raise WorkflowError("saved per-device groups do not match physical device identities")
        _check_saved_prediction_provenance(payloads, metadata, hashes, len(rows))
        engine = parse_csv(payloads["prediction/predictions.csv"], ("row_position", "prediction"))
        mismatch = "keyed predictions differ from the unchanged calculator prediction bundle"
        if len(engine) != len(rows):
            raise WorkflowError(mismatch)
        verified_values = []
        for i, (engine_row, row) in enumerate(zip(engine, rows)):
            if engine_row["row_position"] != str(i):
                raise WorkflowError(mismatch)
            engine_value = number(engine_row["prediction"])
            keyed_value = number(row["prediction"])
            if engine_value != keyed_value:
                raise WorkflowError(mismatch)
            verified_values.append(keyed_value)
    except (KeyError, TypeError):
        raise WorkflowError("saved run metadata is malformed") from None
    outcome_raw = read_regular(outcomes_csv)
    outcomes = keyed(parse_csv(outcome_raw, ("device", "target")))
    if set(outcomes) != set(predictions):
        raise WorkflowError("outcomes must match the exact predicted device cohort; partial, extra or duplicate joins are forbidden")
    joined = [{"id": r["device"], "group": r["group"], "y_true": number(outcomes[r["device"]]["target"]),
               "y_pred": value} for r, value in zip(rows, verified_values)]
    calculator = _load_component("_workflow_saved_scorecard", "scorecard/tools/prediction-scorecard/prediction_scorecard.py")
    try:
        scorecard = calculator.score(joined, grouped=True)
    except calculator.InputError:
        raise WorkflowError("saved-score arithmetic exceeded the supported numeric range; rescale explicitly") from None
    result = {"schema_version": "measurement-saved-score-v1", "config": config,
              "run_receipt_sha256": receipt_sha, "outcomes_sha256": sha(outcome_raw),
              "scorecard": scorecard, "fits_performed": 0, "cohort_rows": len(joined), "limitations": LIMITATIONS}
    payloads = {"scores.json": json_bytes(result), "scored_rows.csv": csv_bytes(("id", "group", "y_true", "y_pred"), joined),
                "report.html": _report("Saved prediction evaluation", config,
                    [f"Scored all {len(joined)} exact predicted devices. No model was fitted or selected.",
                     f"Row MAE: {scorecard['overall']['mae']:.8g}; row RMSE: {scorecard['overall']['rmse']:.8g}.",
                     f"Equal-group MAE: {scorecard['equal_group_summary']['mae_mean']:.8g}. These are descriptive errors on this cohort, not population guarantees."],
                    [("scores.json", "All metrics, provenance and undefined-R² status"), ("scored_rows.csv", "Every exact joined observation and prediction"), ("COMPLETE.json", "Completion and byte checksums")])}
    write_bundle(output_dir, "score", payloads)
    return result
