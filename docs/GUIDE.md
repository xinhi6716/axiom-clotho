# Clotho guide

**English** · [繁體中文](GUIDE.zh-TW.md) · [README](../README.md)

## Install details

Use a fresh output directory for each run. The distribution is `ml-super-calculator`; use `clotho` or `mlcalc-workflow` for measurement workflows, and `mlcalc`, `groupbench` or `clotho tabular` for grouped tables. Dependency installation may need network access; the modelling workflow runs locally.

**Release wheel:** verify the matching wheel against the release's `SHA256SUMS.txt`. The [installation guide](RELEASE_NOTES_0.3.0b7.md#installation-and-reproducible-example) explains offline installation when compatible dependencies are already present. The example CSVs are in the source archive, not the wheel.

## Evaluate a grouped CSV

From the tagged source checkout:

```bash
mlcalc plan run examples/synthetic_materials.csv --target response --group batch \
  --features temperature_c,pressure_mpa,duration_min,material_family
mlcalc run examples/synthetic_materials.csv --target response --group batch \
  --features temperature_c,pressure_mpa,duration_min,material_family --out runs/grouped
```

`plan run` previews the split and fit count without fitting. `run` holds declared groups apart and fits preprocessing on training partitions. For your own CSV, replace the path, target, group and features; exclude IDs, notes and columns unavailable at prediction time.

| Task | Entry point |
| --- | --- |
| Numeric outcome | `mlcalc run`: default comparison includes Dummy mean, Ridge and Extra Trees. |
| Binary outcome | `mlcalc binary`: explicit 0/1 workflow with Dummy, Logistic and Extra Trees. [Binary guide](BINARY_PROTOCOL.md) |
| Predict new rows | `mlcalc predict`: select and refit on labelled training data, then predict from a feature-only CSV. This step does not return a new test score. [Prediction guide for b7](https://github.com/xinhi6716/axiom-clotho/blob/v0.3.0b7/docs/USAGE_REFERENCE.md#predict-new-rows) |

## From measurements to predictions

| Supported input | Start here |
| --- | --- |
| RRAM I–V measurements | Summarize resistance at a fixed condition, one row per device. [Complete RRAM example](../examples/measurement-regression/README.md) |
| FET transfer curves in the canonical schema | Extract criterion VGS and windowed log-current slope from one declared acquisition per lot, wafer and device. [Complete FET example](../examples/fet-device-regression/README.md) |

```bash
clotho init --workflow rram --out my-measurements
```

Use `--workflow fet` for the FET template. `init` writes headers, configuration and a checklist, without inventing measurements or inferring units. Fill in those files, then use `prepare`, `plan` and `run`. Only `score` takes the prediction cohort's later outcomes; it joins saved predictions and does not refit. [Input setup](WORKFLOW_INIT.md) · [Measurement protocol](INTEGRATED_MEASUREMENT_WORKFLOW.md)

## Native Rust on `main`

Start in a separate **current-source checkout** of `main`, not the frozen b7 tag. Rust 1.70+ is required. The first Cargo fetch needs dependency access; the locked build and examples can run offline.

```bash
git clone --branch main https://github.com/xinhi6716/axiom-clotho.git clotho-native
cd clotho-native
cargo fetch --manifest-path rust/Cargo.toml --locked
cargo build --manifest-path rust/Cargo.toml --release --locked --offline
rust/target/release/clotho evaluate \
  --csv rust/clotho-cli/examples/synthetic_process.csv --target synthetic_response \
  --features anneal_temperature_c,film_thickness_nm \
  --group wafer --folds 4 --model ridge --alpha 1 --out native-ridge
```

Run the binary by path to distinguish it from the Python command with the same name. On Windows, the executable is `clotho.exe`. The CSV is a synthetic arithmetic example.

| Available on `main` | Details |
| --- | --- |
| `fit`, `predict`, `evaluate` | Mean, Ridge and kNN regression; documented binary and mixed-feature paths. [Native guide](RUST_NATIVE_WORKFLOW.md) · [kNN target arithmetic](RUST_KNN_BASELINE.md) · [Binary and mixed data](RUST_BINARY_AND_MIXED.md) |
| Bounded nested regression | Tune on inner group folds; reserve outer groups for scoring. [Nested selection](RUST_NESTED_SELECTION.md) |
| `extract-fet`, `extract-rram`, `prepare-measurements` | Native extraction and preparation use their own documented file schemas. [FET](RUST_FET_EXTRACTION.md) · [RRAM](RUST_RRAM_EXTRACTION.md) · [Preparation](RUST_MEASUREMENT_PREPARATION.md) |
| `compare-saved` | Recompute RMSE and baseline-relative MSE skill from three aligned series without fitting. A zero-error baseline leaves skill undefined. [Saved-series contract](RUST_BASELINE_SKILL.md#fit-free-declared-series-cli) |

Default native saved model specifications include selected training rows. Keep them private. The [opt-in Mean summary](RUST_NATIVE_WORKFLOW.md#opt-in-mean-inference-summary) stores summary statistics instead. Python run bundles are not native Rust artifacts; consult the [migration inventory](RUST_MIGRATION_STATUS.md) for exact coverage. Separate release environments are recommended; see the [beta migration notes](CLOTHO_BETA_MIGRATION.md).

## Read and verify outputs

| Run | Look for |
| --- | --- |
| Python tabular | `report.html`, `summary.json`, `predictions.csv`. The HTML has English / 繁體中文 controls. |
| Python measurements | `prediction_rows.csv` for device-keyed predictions. The separate score step produces a report against later observations. |
| Native grouped evaluation | `predictions.csv`, `metrics.json`, and the final `COMPLETE` marker. Treat an output directory without the marker as incomplete. |

[Saved outputs and offline verification](USAGE_REFERENCE.md#outputs): `mlcalc verify` checks artifact bytes on platforms with POSIX no-follow access. Checksums, [query-byte binding](RUST_BASELINE_SKILL.md#opt-in-exact-query-byte-binding-v2) and declared IDs can make an analysis easier to reproduce; they do not establish physical independence or provenance. Reports can contain targets, predictions and IDs; inspect before sharing.

## Scope and limits

- Choose groups from the study design. Distinct names alone do not guarantee independent wafers, chips or sources. Compare row-weighted and group-weighted errors when group sizes differ.
- Measurement routes support specified schemas and regression. Clotho does not infer physical units, establish causality, or guarantee performance on new devices. Example data are synthetic.
- Representation and size limits differ across the Python and native paths. Check source precision before fitting, and see [numeric and resource limits](USAGE_REFERENCE.md#limits-to-understand-before-trusting-a-result) and [native input limits](RUST_NATIVE_WORKFLOW.md#data-contract).

## Reference

- [Examples](../examples/README.md) · [Python reference](USAGE_REFERENCE.md) · [Evaluation protocol](PROTOCOL.md) · [Python API](USAGE_REFERENCE.md#python-api)
- Current-source examples: [optional grouped models](../examples/optional_grouped_study_v1/README.md), [domain-inner evaluation](../examples/domain-inner-tabular/README.md), [forward-window planner](GROUP_FORWARD_WINDOW_PLAN.md), [fixed forward baselines](GROUP_FORWARD_BASELINE_EVALUATION.md), [saved intervals](SAVED_INTERVAL_EVALUATION.md), [RRAM write-pair intake audit](RRAM_WRITE_PAIR_AUDIT.md), [joint dependency groups](../examples/joint-dependency-tabular/README.md).
- [Releases](https://github.com/xinhi6716/axiom-clotho/releases) · [Roadmap](../ROADMAP.md) · [Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [References](REFERENCES.md)
