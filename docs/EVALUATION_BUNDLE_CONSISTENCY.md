# Optional saved regression evaluation consistency

Current source provides `mlcalc validate-evaluation-bundle RUN_DIR` and Python
`groupbench.validate_evaluation_bundle(RUN_DIR)`. This is an opt-in, read-only
consumer, not a new writer format or packaged release. Existing `verify` remains
byte-integrity-only. A rehashed bundle with incorrect metrics can pass `verify`
and fail this check.

## Supported scope

Use the manifest's `schema_version` and `protocol` together when choosing
the validator. The current regression evaluation reader supports:

| Schema | Manifest protocol |
| --- | --- |
| 1.0 | `nested-group-kfold-v1` |
| 1.1 | `nested-group-kfold-distinct-v2` |
| 1.2 | `nested-group-kfold-extended-families-v1` |
| 1.3 | `nested-group-outer-domain-inner-v1` |
| 1.4 | `nested-group-kfold-extended-families-v2` |

Schema 1.1 requires `config.categorical_encoding: distinct-v2`. Schema 1.3
is the domain-inner path. For 1.4, the check includes consistency of declared
inner selection records and relative fitting weights; it does not recompute
inner-validation scores or verify which weights were actually used. Binary,
prediction-only, unknown versions and unknown model families fail closed.
To check a saved regression prediction bundle instead, use
[`mlcalc validate-prediction-bundle`](PREDICTION_BUNDLE_SCHEMA.md).

Checks cover:

- Exact evaluation checksum file set and the bytes used for parsing. HTML is
  hashed but never parsed, rendered or checked against the numerical summary.
- Configured baseline families plus `selected`, exact CSV columns, sequential
  zero-based row positions, finite observed/predicted values and row counts.
- Group labels as literal CSV text: `001`, `NA`, `nan` and `Inf` are identities,
  not numbers or missing values. Quoted commas/newlines retain CSV semantics.
- Group counts, complete fold coverage, one held-out fold per group, and each
  outer audit's train/test group lists, row counts, group counts and zero overlap.
- The declared outer seed must allow every scheduled inner seed. Retained
  inner seeds must match `random_state + outer_fold + 1` when both fields are
  available. These integer checks do not depend on NumPy version. Replaying
  randomized fold membership still requires a matching NumPy version;
  omitted seed fields in narrow historical receipts stay optional.
- Summary schema, selection objective and primary entry consistency.
- The sorted held-out row loads must match the greedy largest-group-first
  schedule for outer folds and any retained grouped inner ledger, regardless
  of NumPy version. Choosing any tied least-loaded fold gives the same load
  multiset, not necessarily the same group membership or fold order. Domain
  inner folds use a different schedule and are excluded from this check.
- All overall, per-group and per-fold metrics, recomputed with the current shared
  `regression_metrics` arithmetic and group aggregation parity-tested against the
  writer's `grouped_metrics`. Group ordering follows first occurrence;
  folds follow writer order. Counts, identities, field sets and null R² are exact.
  Float scores use `math.isclose(rel_tol=1e-10, abs_tol=1e-12)` to accommodate CSV
  float round trips. MAE, RMSE and their group summaries must additionally be
  nonnegative and agree on exact zero; signed zero counts as zero. When schema
  1.4 declares the reader's NumPy version, positive error magnitudes also use
  the replay value's scale: the absolute allowance is capped at four ULPs
  (units in the last place). This prevents fixed-unit tolerance from hiding
  large proportional discrepancies on tiny targets. This tolerance
  is not a scientific error bound, unit inference
  or guarantee of sensitivity to smaller edits. Constant observed targets require
  null R², not sklearn's substituted score. A nonzero CSV token that rounds to
  zero is rejected before recomputation. Arithmetic overflow/underflow failures propagate.

## Bounds and failure behavior

POSIX no-follow/directory-relative access is required. Limits are 16 KiB checksums,
16 MiB each for manifest, summary and CSV, 64 MiB HTML, 20,000 rows and at most
20,000 groups/folds. CSV numeric tokens are at most 64 characters; JSON numeric
tokens are at most 100. JSON duplicate keys and nonfinite values are rejected.
These are input bounds, not a latency guarantee. The consumer builds stable
row/group/fold partitions once, retaining within-partition input order. It calls
the current shared regression metric arithmetic for each group and fold, reusing group
scores across their single held-out fold. Group-weighted reductions retain the
writer's first-occurrence order, metric definitions and float64 arithmetic.
This removes repeated full-row scans per group/fold without changing writers.
The explicit train-group lists in every fold audit still require work proportional
to their saved size, potentially groups times folds; this is not a claim of
universally linear runtime or qualification of every maximum-size bundle.
The bounded JSON parser is shared with the prediction checker, so its parse
errors may carry the `Prediction bundle schema` prefix. No source paths are read.

The same buffered bytes are checked and parsed, and file signatures are checked
again after computation. Symlinks, mismatched checksums, oversized inputs and
observed concurrent changes fail. There is no lock or filesystem-atomic snapshot;
use an idle directory. Unlisted files are not read. API failures raise ValueError
(or filesystem errors); CLI failures return status 2 and success returns 0.
The result names the checked scope and unvalidated metadata.

## What a pass does not establish

This only establishes internal consistency of retained outer-validation rows and
metrics within the declared tolerance. It does not authenticate origin, prove
that fitting happened or validate scientific independence, model quality or
causal claims. An invented but internally consistent bundle can pass. Features,
source digests, environment metadata, model parameters and inner-selection records
are not independently reconstructed or verified, even where declarations are
consistency-checked. No models are loaded/refit, no network calls
are made and no artifacts are written. Inner-validation predictions are not
recovered. Synthetic tests establish plumbing, not real-data performance.

## R² centering and older bundles

Current source computes nonconstant-target variance after subtracting an observed
anchor, then the mean in those centered coordinates. This prevents a large
common offset from rounding the direct mean enough to corrupt otherwise finite
R². Singleton/constant-target R² stays null; MAE, RMSE and bias formulas and
overflow/underflow rejection are unchanged. This is not an arbitrary-precision
or all-scale guarantee, nor a promise of bit parity with another library.

Older bundles keep their original bytes. Byte-integrity `verify` is unchanged.
The optional numerical validator may reject an older bundle whose R² used the
less stable direct mean and differs beyond its existing tolerance; it never
rewrites that bundle or silently substitutes corrected values. Ordinary small
last-bit R² changes remain subject to the same documented tolerance. No schema
version is changed: the metric definition is still R², not a new estimand. Keep
the producer source version and original outputs when auditing historical runs.

If the exact saved run matters, record the SHA-256 of its original `checksums.json` separately when releasing the run. Later, run
`mlcalc validate-evaluation-bundle RUN_DIR --expected-checksums-sha256 HEX`
with that independently stored digest. This rejects a different yet internally consistent run before checking its payloads. Hashing a received bundle and immediately supplying its own digest does not establish provenance. The option can be combined with `--require-run-key`; neither check authenticates original training data or executed code.
