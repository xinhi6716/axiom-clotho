# Evaluate saved prediction intervals (descriptive only)

This local calculator scores **already saved** observations and lower/upper
bounds. It does not generate intervals, fit or load models, calibrate anything,
contact a service, or change existing evaluation/prediction bundles. This is a
general-purpose ML Super Calculator utility, not a semiconductor-specific model.

In current source, the main CLI also provides this operation:

```sh
mlcalc evaluate-intervals saved_intervals.json
mlcalc evaluate-intervals --help
```

This alias is a source addition after `64da0e4`; it is not in frozen a3 or
packages built from that snapshot. The existing module command below remains
available. Both routes use the same parser, evaluator and stdout JSON; help and
argument errors display the canonical name `mlcalc evaluate-intervals`.

```sh
PYTHONPATH=src python -m groupbench.interval_evaluation \
  examples/saved-interval-evaluation/invented_voltage.json
```

The example is wholly invented voltage data, not measurements or evidence of
materials/semiconductor performance. Output is JSON on stdout only; rejection
produces stderr and exit code 2, without a partial report. No output file is
opened. If redirecting stdout, choose a new path: a shell can truncate an input
file before Python starts. After installation, omit `PYTHONPATH=src`.

The Python API is deliberately separate from training:

```python
from pathlib import Path
from groupbench.interval_evaluation import load_document, evaluate_saved_intervals

document = load_document(Path("saved_intervals.json").read_text(encoding="utf-8"))
report = evaluate_saved_intervals(document)
```

Use `load_document` for JSON, rather than first parsing decimal tokens to float.
The CLI reuses the saved-budget utility's bounded regular-local-file reader:
explicit symlinks to regular files are supported, but directories, FIFOs and
devices are rejected. It checks file type before opening and on the descriptor;
where supported, nonblocking open guards a substituted FIFO. Use trusted, idle
files. These checks are not an atomic snapshot, hostile-filesystem sandbox or
storage deadline. UTF-8 decoding and the 8-million-**character** limit apply.

## One explicit cohort, no dropped failures

Version 1 requires exactly the following document keys:

- `schema_version`: integer `1`, not boolean.
- `metadata`: exactly `target_definition`, `value_unit`, `group_definition`,
  `cohort_definition`, each nonempty trimmed text of at most 2048 characters,
  without C0 control characters (U+0000–U+001F). State the common target, physical/reporting unit,
  what a group represents, and which observations belong in the cohort.
- `expected_row_ids`: the complete declared cohort's unique text identifiers.
- `alpha`: `null`, or **one fixed miscoverage** strictly between 0 and 1 for
  every row. For example, `0.2` declares nominal coverage `0.8`, not `0.2`.
- `rows`: each row has exactly `row_id`, `group`, `observed`, `lower`, `upper`,
  `status`. The only accepted status is the literal string `"ok"`.

Both lists must contain 1–20,000 entries. Row identifiers are case-sensitive,
nonempty trimmed text, at most 256 characters, without C0 control characters (U+0000–U+001F).
The rows must match `expected_row_ids` **exactly once**, regardless of order.
Missing, extra or duplicate rows, non-`ok` status, missing/nonfinite values,
unknown keys and reversed bounds reject the entire cohort. A point interval
`lower == upper` is permitted. Every summary uses the same validated rows; an
error does not produce coverage from one subset and widths from another.

Do not remove failed rows before preparing input. A row omitted from *both*
lists cannot be discovered. Units and target definitions are shared **user
declarations**, not verified facts: the utility cannot detect secretly mixed
units, different target definitions, bad joins or leakage from numeric values.
It does no unit conversion or normalization. A report is not provenance proof.

## Compare two saved interval sets

```sh
mlcalc compare-intervals reference.json candidate.json
clotho tabular compare-intervals reference.json candidate.json
```

Pass the input documents used by `evaluate-intervals`, not its output
reports. The documents must contain the same exact non-null alpha, target
and unit metadata, row roster, row-to-group bindings, and observations.
Row order can differ. The command writes one descriptive JSON object to
stdout with row-weighted and equal-group scores, including `b_minus_a`
(candidate minus reference). The exact interval-score difference is a
rational string. Mismatched or invalid inputs exit 2 without a report. No
models are loaded or fitted and no files are written; the supplied matching
cohort and alpha do not establish future coverage.

The additive `interval_score_weight_sensitivity` block describes the same
fixed-alpha score and frozen roster as the estimand moves from pooled rows to
balanced groups. If `w` is the equal-group mixture weight, the B-minus-A
difference is `(1-w) * row_weighted_delta + w * equal_group_delta` on
`0 <= w <= 1`. The block gives the preferred arm (`a`, `b`, or `tie`) at
each end, and reports whether ties occur at no, all, or one weight. A unique
tie uses an exact rational string, including an endpoint tie at 0 or 1;
otherwise the weight field is null. Below a unique tie the preference
matches the row-weighted end, and above it the equal-group end. For example,
deltas −1/2 and +1 favor B for `w < 1/3` and A for `w > 1/3`, even when
the two rendered arm means round to the same number. This is descriptive
sensitivity, not guidance to choose a weight after observing outcomes.


## Coverage, width and interval score

For row `i`, let observed value be `y_i`, bounds `l_i <= u_i`, and let `g(i)`
be its declared group. Endpoints are **closed**:

```text
c_i = 1 if l_i <= y_i <= u_i, otherwise 0
w_i = u_i - l_i
s_i = w_i + (2/alpha) * [(l_i-y_i) 1{y_i<l_i} + (y_i-u_i) 1{y_i>u_i}]
```

The interval score is the negatively oriented score in Gneiting and Raftery
(2007), §6.2, p.370, Eq.(43), for **central equal-tailed** interval forecasts
with quantile levels `alpha/2` and `1-alpha/2`. This is symmetry of probability
tails, not necessarily equal numeric distances from a median. Providing alpha
declares this interpretation; the utility does not verify it.
Primary source: [author-hosted JASA paper](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf),
[DOI 10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437).

Coverage is dimensionless. Width and interval score are in the same units as
the target. At the **same alpha, target, units, cohort and weighting definition**,
smaller interval score is preferred. Do not sum or rank scores across different
datasets, units or alpha levels. Narrow width alone cannot select a better model.
With `alpha: null`, coverage and width remain available, but interval score and
nominal coverage are `null`; no alpha is inferred from observations or bounds.

For any row quantity `z_i` in `(c_i, w_i, s_i)`:

```text
row-weighted mean = (1/N) sum_i z_i
group mean z_g = (1/n_g) sum_{i:g(i)=g} z_i
equal-group mean = (1/G) sum_g z_g
```

The report contains `row_weighted`, `equal_group`, each `groups` summary, and
all `observations`, plus exact cohort counts and zero omitted rows. Groups are
not automatically independent units. Repeating all rows of one group with new
row IDs changes its pooled row weight but not its equal-group mean or weight.

### Hand-check the invented example

With alpha `0.2`, group A has observations `0, 1, 3` and bounds `[0,2]` for
each; group B has observation `10` and bounds `[0,0]`.

| Quantity | Four row values | Row-weighted | Equal-group |
|---|---|---:|---:|
| Covered | 1, 1, 0, 0 | 1/2 | 1/3 |
| Width (V) | 2, 2, 2, 0 | 3/2 | 1 |
| Interval score (V) | 2, 2, 12, 100 | 29 | 158/3 |

Nominal coverage is `4/5`, **not** either measured coverage. Both `y=0` and
`y=2` are covered by `[0,2]`; `[1,1]` covers `y=1` with width and score zero,
but misses `y=0`, giving score `10` at alpha `0.2`. `[2,0]` is rejected, not
swapped. None of these calculations establishes future coverage or calibration.

## Exact input semantics; approximate reported numbers

`numeric_semantics` is included in each report. This utility does not silently
turn integer or decimal inputs into binary64 before comparing interval bounds:

- JSON integers remain exact integers; decimal tokens become exact `Decimal`.
- Python API numeric values may be built-in `int`, `Decimal` or finite built-in
  `float`. A float means its **exact already-stored binary64 ratio**, not the
  decimal spelling of its display. Booleans, numeric strings, complex numbers,
  NumPy target/bound scalars and other numeric classes are rejected explicitly.
- Comparisons, widths, penalties and both levels of averaging use standard
  library `Fraction` arithmetic. Group means are never averaged after rounding.
- All metric names end in `_approx`: final values are rounded to binary64.
  Distinct exact scores can round to a tie. Any nonfinite result, overflow or
  nonzero value rounded to zero rejects the whole document, including every
  numeric input (also alpha) or a within-group mean. Zero itself is valid where
  the field permits it. Rescale into practical units rather than clipping.
- The report retains `observed_exact`, `lower_exact`, `upper_exact` as canonical
  rational strings (`"1/10"`, for example), not rounded endpoints. Likewise,
  `alpha_exact` and `nominal_coverage_exact` accompany their `_approx` fields.
  Tiny positive alpha can make nominal coverage *round* to `1`; alpha very
  close to one can itself round to `1`. Consult the exact companions, not an
  apparent rounded 100% label. These fields do not represent guarantees.

For example, integer observation `2**60+1` misses point interval
`[2**60,2**60]`. If the caller already converted all three to binary64, the
observation has been rounded down and is now covered. Similarly, exact JSON
decimal `0.1` differs from Python float `0.1`. The exact report strings make
these differences inspectable; rounding them for display can give an apparent
coverage/boundary contradiction. The calculator cannot recover precision lost
before the call. Preserve the original saved input alongside the report.

The float output range is checked, but intermediate rational arithmetic need
not fit float: alpha `1e-310`, zero-width `[0,0]`, and observation `1e-310`
produce finite score `2`. Conversely, finite endpoints `[-1e308,1e308]` have
unreportable width and reject. An input such as `1e-400`, or a nonzero average
below the output range, rejects rather than appearing as zero.

### Bounds apply to the Python API too

- Built-in integers: absolute value `< 10**100` (at most 100 decimal digits).
- Decimal: finite, at most 100 coefficient digits and absolute tuple exponent
  at most 400, checked **before** expanding a rational or integral group ID.
  This is a representation bound: excessive trailing digits/exponents are not
  silently normalized. JSON integer tokens are length-checked before `int`;
  JSON decimal tokens are limited to 1024 characters before `Decimal` parsing.
- Finite built-in float numeric values use their stored binary64 ratios; the
  decimal coefficient-digit cap is not applied to that binary representation.
- These bounds also bound the exact rational source strings in the report.
  They are resource limits, not a physical unit or scientific validity check.

## Group identity is separate from score arithmetic

Raw group IDs reuse the same `validate_groups` validator as ordinary evaluation,
before any NumPy numeric promotion. Distinct integer IDs `2**60` and `2**60+1`
remain distinct. Equivalent stored numeric IDs `1` and `1.0` share a group.
Numeric and text identifiers cannot be mixed. Missing, boolean, nonfinite,
container, blank and NUL-containing identifiers reject the entire document.
Text IDs preserve whitespace and Unicode identity; `"1"`, `"01"`, `" 1"`
and `"1 "` are different (row IDs have the stricter trimmed-text rule).

For bounded document input, text groups are at most 1024 characters and integer
groups at most 100 decimal digits. API floating group IDs supported by the shared
validator must have numerator and denominator of their exact ratios each at
most 4096 bits. Unlike score values, the shared validator supports NumPy numeric
group scalars within those bounds. Decimal group IDs must be bounded exact
integers, converted to `int` without loss. For fractional decimal identifiers,
use text IDs consistently; no decimal-to-float group conversion is performed.

No grouping rule proves exchangeability or independence. This utility is not a
conformal predictor or calibration algorithm, and supplies no new confidence
intervals, population inference, future coverage guarantees or automatic
physical/process decisions.

## Inspect which side is missed (current source)

The additive `tail_misses` report section describes observations strictly below
`lower` or strictly above `upper`. Endpoints, including point intervals, remain
covered. Each observation now also records boolean `below_lower` and
`above_upper`; exactly one of these or `covered` is true. Existing coverage,
width and interval-score fields and the version-1 input contract are unchanged.
Consumers that reject unknown output fields must explicitly accept these new
fields before using this source revision; frozen releases are not changed.

`tail_misses.row_weighted` and each `tail_misses.groups` entry include
`n_rows`, integer `below_lower` / `above_upper` counts and corresponding
`below_lower_rate_approx` / `above_upper_rate_approx` rates. Counts plus covered
counts equal the cohort/group row count. `tail_misses.equal_group` averages
exact within-group rates, not rounded displayed rates, and reports `n_groups`.
There is no equal-group pseudo-count: groups of different sizes have equal
weight only in those rates. Values are computed even when `alpha` is null.

For three invented device-A rows (-1, 0, 1) and one device-B row (2), all
with bounds [0,1], pooled below/above rates are both 1/4. Equal-group rates
are instead 1/6 below and 1/2 above. This can reveal a one-sided miss pattern
hidden by overall coverage. It is **not** a calibration test, evidence of
exchangeability, a cause-of-bias diagnosis, an extrapolation detector, a model
selection rule or a guarantee for new devices. Do not tune on the evaluated
cohort to make these descriptive rates look better.

## Opt-in exact comparison with the declared reference

`diagnose_saved_interval_reference(document)` returns a **separate sidecar
object**. The default `evaluate_saved_intervals` return value and
`mlcalc evaluate-intervals` JSON remain unchanged; no diagnostic is inserted
unless the separate API is called. No new CLI option, model fit, calibration
step, file write or interval construction is added.

```python
import json
from groupbench.interval_evaluation import load_document, diagnose_saved_interval_reference

# Use exactly the same frozen saved-interval document, not a selected subset.
document = load_document(saved_json_text)
sidecar = diagnose_saved_interval_reference(document)
print(json.dumps(sidecar, indent=2, sort_keys=True, allow_nan=False))
# To save deliberately, choose a separate new file; refuse an existing file.
# with open("interval-reference.json", "x", encoding="utf-8") as output:
#     json.dump(sidecar, output, indent=2, sort_keys=True, allow_nan=False)
```

The sidecar has `schema_id: mlcalc.saved_interval_reference_diagnostic` and
its own `schema_version: "1.0"`; it is not an evaluation or prediction bundle.
It reruns the same complete-cohort validation before deriving counts and does
not read or write any file. It cannot prove that the caller froze endpoints or
alpha prospectively, nor bind itself to an independently saved artifact.

For declared alpha, the reference is `(1-alpha, alpha/2, alpha/2)` for coverage,
below-lower and above-upper rates. For each of `row_weighted` and `equal_group`,
`observed_rate_exact` and `observed_minus_declared_exact` use Fraction-style
strings such as `"1/2"`, `"-3/10"` and `"0"`. Positive coverage difference means
more observations were covered than the declared reference on this cohort;
positive tail difference means more misses on that side. The three observed
rates sum to one and the three signed differences sum to zero exactly.

These differences are **not calibration errors to optimize to zero**. Besides
finite-cohort variation, discrete mass and closed endpoints can produce nonzero
differences with correct predictive quantiles. A genuinely deterministic value
has correct point bounds `[y,y]`, coverage one and no tail misses for any positive
alpha. That positive coverage difference is not a defective forecast. There is
no pass/fail threshold, significance test or future-coverage guarantee. Do not
retune alpha or endpoints using these already-scored outcomes.

`row_weighted.counts` and `n_rows` expose the pooled numerators and denominator.
`group_counts` retains each normalized group label, row denominator and covered /
below / above counts; `equal_group.n_groups` is the count of these declared groups.
Equal-group rates average exact within-group fractions, not rounded rates and
not pooled rows. This is **not an independent-source count or a binomial sample
size**. The `support` block explicitly leaves independence unestablished.

With `alpha: null`, observed rates and counts remain available, while the
declared reference and signed differences are null. No alpha is inferred.
All new numerical outputs are exact strings: even a valid tiny alpha whose
half would underflow binary64 retains an exact reference. Existing input-range
checks still apply; the sidecar does not create new float-conversion failures
or reinterpret closed endpoints or ties.

For three group-A rows `(-1,0,1)` and one group-B row `(2)`, all with bounds
`[0,1]` and alpha `1/5`, row coverage is `1/2` and its difference is `-3/10`;
equal-group coverage is `1/3` and its difference is `-7/15`. Row tail differences
are both `3/20`; equal-group below/above differences are `1/15` and `2/5`.
Repeating all A rows changes their pooled row weight, not their equal-group
weight. These are invented arithmetic checks, not independent replication.

The sidecar includes declared metadata and group labels; review it before
sharing. It does not replace coverage, width or the existing interval score,
rank methods by coverage alone, or authenticate input provenance. Compare
methods on the same frozen rows, endpoints/protocol, alpha, target, units and
weighting definition; keep failures rather than silently changing the cohort.

### Sensitivity to one shared target readout offset

The Python helper `bound_paired_interval_scores_common_offset` accepts
`(row_id, reported_truth, a_lower, a_upper, b_lower, b_upper)` rows, a
separately frozen `(row_id, group)` roster, the common central `alpha`,
and a closed interval `offset=(lower, upper)`. Every true outcome is
its reported value **plus the same offset**; the forecasts stay fixed.
Use this model only if an independent measurement supports that exact
structure and bounds. Sharing a device or instrument alone is insufficient.
This helper does not include per-row residual errors or calibrate forecasts.

It returns sharp B-minus-A interval-score difference ranges for both equal
rows and equal groups, with the smallest attaining offset for each end of
each range. Negative values favor B. It sums the changes in the piecewise
linear score difference at adjusted forecast endpoints; evaluating only the
two allowed offset endpoints can miss a sharper internal bound. Independent
per-row outcome boxes may give a broader outer range and obscure a ranking
under the shared-offset model. None of these intervals are confidence or
prediction intervals. Do not choose a calibration bound based on scored
outcomes; keep the calibration evidence separate and forecast history intact.

### Fixed-horizon failure risk with intermittent observations

Use the Python helper `bound_paired_failure_risk_at_horizon` for two
separately observed matched attempts per pair. Supply a frozen complete
`(pair_id, group)` roster and rows
`(pair_id, a_last_event_free, a_first_failed, b_last_event_free, b_first_failed)`.
Use elapsed times on the same scale, and `None` for an unobserved time.
Pairing and the biological or physical meaning of the failure event are
declared, not inferred. Use absorbing failure or certified first-onset
records: a passing spot check alone cannot rule out a recoverable failure
before that check.

With event time `T`, last confirmed event-free time `L` and first
confirmed failed time `U`, this helper uses `L < T <= U` wherever
those bounds exist. The fixed horizon includes events exactly at the
horizon. If a time gap includes the horizon, the attempt contributes to
both logically possible states; missing follow-up stays in the denominator.
Compare row-weighted and equal-group risk and B-minus-A risk ranges;
lower is better. Intervals are sharp under the declared independent
feasible time ranges and do not imply confidence, extrapolated reliability,
or causal attribution. Do not optimize the horizon or exclude failed
attempts based on the scored outcomes.

### Cumulative onset prediction under interval observation

The Python helper `bound_paired_onset_brier_paths` compares saved cumulative
first-onset forecasts on one common, frozen list of increasing elapsed
horizons. Supply a separate `(episode_id, group)` roster and rows
`(episode_id, last_event_free, first_failed, a_probabilities, b_probabilities)`.
Each pair must use the same origin and information; both forecast vectors
must cover every horizon and be nondecreasing in [0, 1].

For a genuine first-event process, possible outcome paths are consecutive
zeros followed by ones. Keep one onset time for the entire paired path,
not a separately chosen outcome per horizon. The helper returns exact
B-minus-A mean Brier sensitivity ranges, equally weighting horizons within
episodes, and then weighting by rows or by groups. Negative favors B.
It does not fit a time-to-event model, infer censoring mechanisms, or
produce confidence intervals. If events can reverse and only isolated
snapshots were observed, do not treat a passing snapshot as authenticated
event-free history or use this monotone-path restriction.

### Shared gain and offset in a paired squared-error sensitivity check

Use `bound_paired_mse_affine_calibration` when independent bench evidence
certifies jointly admissible gain and offset. Pass the vertices of that
closed convex set as `(gain, offset)` points and keep original forecasts
fixed. Supply a complete independently frozen `(row_id, group)` roster
and `(row_id, reported_target, a_forecast, b_forecast)` rows. The same
calibration applies to all outcomes, in the stated units. Do not call
this when instruments need different calibrations or the uncertainty set
is supported by separate hard constraints that do not imply a convex hull.

B-minus-A squared error is affine in the gain and offset because the two
squared true-target terms cancel on each shared row. The returned extrema
and attaining points therefore apply to the entire certified hull. Negative
differences favor B; row and equal-group weights are distinct. Using the
Cartesian product of the separate gain and offset ranges may allow
unphysical combinations and obscure the result. These are conditional
sensitivity ranges, not estimates of calibration or a confidence interval.
Use forecasts committed before outcome access and externally established support.
