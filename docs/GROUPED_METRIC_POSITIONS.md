# Positional group membership in regression scoring

Current source asks pandas for positional membership arrays directly when
computing grouped regression scores. The previous implementation requested a
separate pandas `Index` for each group, then converted it into an array.
Both paths operate on the same validated group identifiers and a newly created
RangeIndex. Encounter order, row order within each group, numeric arithmetic,
validation, per-group-then-overall scoring order and equal-group weighting remain
unchanged. This is not a new model, split strategy, metric or Rust backend.
Binary scoring is unchanged.

Grouped scoring validates the two complete source vectors once. It then scores
each positional slice of those validated binary64 arrays (and the pooled
arrays) without another input-conversion or finiteness scan. Every slice still
runs the same checked arithmetic, in the same order. RMSE and defined R²
reuse the computed elementwise squared residuals, but each keeps its original
NumPy reduction; there is no new accumulation rule, approximation, or score
semantics. Standalone regression scoring still validates its own source inputs.

## Reproduce a bounded end-to-end comparison

With the current source and existing dependencies:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/grouped_metric_positions.py --case all --repeats 9
```

This **fits models on wholly synthetic data**, unlike the no-fit preflight
benchmarks. It calls the public `fit_predict` workflow with dummy and ridge,
three inner folds, ten numeric predictors and 100 query rows. Fixed cases are
2,000 rows with 20 or 500 declared groups, and 5,000 rows with 1,250 groups.
No measurements, model weights or remote services are downloaded. No result
bundle or other file is written; JSON is printed to stdout. Shell redirection,
if used, is the caller's write operation.

The 100 query feature rows are copied from the beginning of the synthetic
training feature table before target and group columns are attached. This is an
intentional comparison of two processing paths on identical inputs, not a
held-out prediction study. Do not use the query outputs to assess accuracy,
leakage controls or generalization to new groups.

Each case warms both paths once, then alternates their order within each pair.
At nine repetitions this is 20 calls per case, with the current plan reporting
14 pipeline fits per call. Allowed repetitions are 1 to 21; these counts are not
a bound on solver runtime or memory. The reference changes only the estimator's
group-membership construction back to the labeled-index path. Timings include
the public workflow and exclude patch setup and result comparison.

Every call's serialized predictions, manifest, selection records and audits
must match the first result exactly, including feature and training fingerprints
and source provenance. Fitted-estimator internals and DataFrame dtype/index
metadata are not compared by this benchmark.
Only timestamps and elapsed time are excluded. Any mismatch aborts the
comparison. Full raw samples, per-pair ratios, separate medians and the number
of faster pairs are reported. There is no timing assertion in the test suite.

Shared-host load can change during a run, so a ratio of two separate medians
can disagree with the typical paired ratio. Read the individual samples and
repeat on the intended machine and workload. Paired timings reduce but do not
eliminate noise. Few-group workloads may see no material benefit; different
models, group sizes or feature types need their own measurements. These checks
establish neither real-data accuracy nor a broad speed guarantee.

## Regression checks and fallback

The frozen mask-based reference in `tests/test_grouped_metric_positions.py`
checks exact metrics and error behavior, including invalid scalar types,
numeric precision, overflow/underflow, unequal groups, singletons, literal group
identity and nonmutation. Larger interleaved cases check the many-group path.
A separate test confirms that scoring no longer requests labeled group indexes.

If a supported pandas version changes positional ordering or exact outcomes,
do not relax the assertions or change scores to retain a timing result. Revert
the membership accessor to the labeled-index reference, rerun the full suite
and repeat the end-to-end comparison. A single host's result does not establish
the untested Python, pandas or platform compatibility matrix.

## Reference current error versus read decisions

`compare_grouped_read_references` compares two fixed, externally
predicted reference currents on a frozen map/draw roster. Each simulated
or measured draw has a binary resistance state and observed current.
A current at the reference is called LRS. The reported continuous target
is the midpoint of the two observed state means; balanced read success
weights both states equally, then maps within each group and groups
equally. A smaller reference error need not improve read decisions.
Keep group-level summaries, actual state mis-ordering and all attempts;
these metrics do not establish out-of-sample status or independent devices.

The optional `include_empirical_ceiling=True` reports the best empirical
balanced success from a separately chosen, high-current-LRS threshold per
labeled map. Equal currents cannot be split, constant decisions are permitted,
and the ceiling and gaps use the same equal-map and equal-group weights as the
predictions. A low ceiling points to overlap or inversion under this decision
rule; a large gap points to avoidable *on these same labels* threshold loss.
Do not use these retrospective thresholds to choose parameters or present
the ceiling as external predictive accuracy.

When hardware or deployment requires one common threshold, opt into
`include_shared_empirical_ceiling=True` to report both ceilings and their
difference under the same weighting. Tied currents cross the shared cutoff
simultaneously even if they are from different groups. A nonzero difference
quantifies the retrospective cost of enforcing one cutoff on these maps;
it neither establishes that per-map thresholds generalize nor licenses fitting
on the labeled evaluation cohort.

Use `bound_grouped_read_success_difference` when the true resistance state
is declared for every planned draw but some currents are missing or bounded
by the instrument. Supply the full roster and a shared current (point,
closed interval, or missing) for each draw. The two decisions can differ
only in the half-open interval between their thresholds. The function
bounds their paired B-minus-A balanced-success contrast under equal-state,
equal-map, and equal-group weighting without imputing different currents
for the two methods. Bounds are sharp for separately varying supports, not
a confidence interval or a way to infer missing true states.

## Error direction for paired vector outputs

`paired_vector_projection_errors` uses a frozen vector/channel roster to
separate along-target amplitude error from perpendicular shape error.
Positive scalar gain can keep cosine similarity at one while materially
changing channel error. The two dimensionless components exactly sum
to squared error divided by target energy; groups and then vectors are
weighted equally at their respective levels. Zero-target vectors retain
their absolute channel error and are counted but cannot turn the relative
result into a false zero. The held-target projection is diagnostic only:
using it to correct held predictions would leak the answer.

## Recall across planned checkpoints

`bound_grouped_recall_trajectories` reports separate exact bounds for ever
succeeding, succeeding at the final checkpoint, staying successful across the
planned terminal window, and becoming unsuccessful after an earlier success.
Unknown checkpoints remain in the fixed schedule and are not dropped or
counted as automatic failures. Equal-query means within each group are
averaged equally across groups. Bounds concern the recorded checkpoints,
not continuous-time dynamics, and each endpoint is marginal: different
missing completions may attain different events' bounds.
