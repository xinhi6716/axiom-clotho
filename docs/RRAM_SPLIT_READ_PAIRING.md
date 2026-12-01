# Split-read pairing with a certified clock-rate range

Use `tools/preflight_rram_split_read_pairing.py` to compare independently
labelled pre/post metadata, without outcome values. For timed rosters, use
`chip,address,lane,episode,condition,clock,epoch,earliest_tick,latest_tick`.
Same-device declarations alone do not establish time order or physical
lineage. Pairing and timing checks are separate.

```sh
python tools/preflight_rram_split_read_pairing.py \
  --pre-roster pre.csv --post-roster post.csv \
  --check-declared-timing --declared-delay-ns 1000000000 3000000000 \
  --clock-rate-bounds-manifest certified-rates.csv
```

The separate manifest is a CSV with exactly the header
`clock,epoch,min_ticks_per_second,max_ticks_per_second`. Each clock/epoch
pair must be unique; rates are positive decimal integers and the minimum
cannot exceed the maximum. A rate range must conservatively cover the
clock over the full interval between captures, not just its nominal
frequency or a single calibration point. The tool checks these
declarations; it does not authenticate a certificate, estimate
oscillator drift, or align different clock epochs.

For a strictly forward same-epoch pair, let `d_min` be post-earliest
minus pre-latest and `d_max` be post-latest minus pre-earliest (ticks).
If the certified rate lies in `[r_min, r_max]` ticks/second, the delay is
enclosed by `[d_min/r_max, d_max/r_min]` seconds. The classifier uses
integer cross-products to test the entire enclosure against a closed
nanosecond window. Any overlap that is not fully contained, including
contact with a boundary from outside, fails the declared timing gate.
Missing rates or incompatible clock/epoch declarations are reported,
not dropped from the exact identity/condition pair denominator.

For example, a delay of 3–6 ticks at a nominal 3 Hz would fit a 1–3
second window. A certified 2–4 Hz range permits 0.75–3 seconds, so it
does not pass. If the rate really is certified exact, the original
`--clock-rate-manifest` (`clock,epoch,ticks_per_second`) remains available.

## Two-read ADC address-relabel diagnostic

For complete sixteen-lane ADC groups accepted by
`tools/preflight_rram_two_read_capture.py`, optionally add
`--diagnose-adc-address-relabel`. This separate diagnostic counts exact
ordered before/after code profiles where both the declared capture and
native address differ. It reports unordered matching pairs, distinct
matched code vectors, and address-group occurrences with any such partner.
The existing `--diagnose-adc-profile-reuse` checks the same native address
instead; both flags may be used together. The exact code vector retains lane
and read direction, but the comparison ignores elapsed time. Identical
quantized profiles are a review signal, not proof of relabeling, capture
dependence, or physical identity. Neither diagnostic changes admission or
upgrades retention evidence.

## Two-read ADC offset forecasts at the accepted code limits

Add `--diagnose-adc-offset-projection` to compare address-held-out
persistence, pooled median-offset, and same-lane median-offset predictions
on exactly the same lanes before and after projection onto accepted final
codes [2, 64]. Offsets are fit once per held address, without using its
observed changes; the two evaluations use those same offsets. The original
`--diagnose-adc-offset-transfer` comparison remains unbounded. The added
transition tables count whole addresses by unbounded ordering (rows) and
projected ordering (columns), so aggregate improvements need not obscure
changes in relative ranking. Counts distinguish predictions strictly below
or above the accepted codes; equality at an endpoint counts as in-support.
For an accepted observed code, its absolute error saved equals the distance
between the original prediction and its projection. This is a retrospective
comparison of integer codes; the accepted endpoints are not evidence of
hardware saturation or an analog gain range.


## ADC offset transfer with a frozen numerical-address embargo

Use `--adc-offset-embargo-radius DISTANCE` when a single-address holdout
may overstate fit quality for locally clustered addresses. Choose the
nonnegative integer radius before inspecting outcomes. For each query
address `a`, fit pooled and lane-specific lower medians using only recorded
addresses `b` with `abs(b-a) > DISTANCE`. A sparse address roster uses
actual integer distances, not row rank; no missing addresses are invented.

The unbounded ordinary, embargoed, and persistence errors use the same
supported queries. The fit-size histogram includes empty fits; they are
unsupported and never treated as zero error. A radius of zero reproduces
ordinary single-address holdout when another address exists. The optional
3-by-3 tables track transitions in each model's error order relative to
persistence on that common population. This sensitivity is distinct from
accepted-code output projection. Numerical addresses need not represent
physical proximity or shared circuitry, and the within-capture comparison
does not establish physical calibration, a chronological test, or transfer
between chips.

## ADC starting-code support and held-address conditional offsets

Use `--adc-initial-code-min-fit-addresses N` to compare persistence, the
ordinary pooled lower-median shift, and a lower-median shift at each exact
starting ADC code. Declare positive `N` before reading outcomes. For each
held address, neither comparator trains on any lane from that address.
Repeated lanes at another address count as **one** support address for a code,
but all of their signed shifts enter the lower-median fit. The ordinary
pooled fit uses all other-address shifts, even at codes not evaluated on the
held address.

All three errors use the same lanes whose starting code occurs at least
`N` other addresses. The report keeps unsupported lanes in the support
denominator, counts full/partial/empty address support, and leaves errors null
when no lane qualifies. To require complete support, check that
`unsupported_native_lane_pairs` is zero. Address-level comparisons sum
absolute errors over the same supported lanes in that address. No interpolation,
fallback at unseen codes, clamping, or numerical address embargo is applied
in this diagnostic. It does not establish hardware calibration, causal
dependence on the starting code, cross-capture transfer, or retention.


### Diagnose a single constant rate across paired reads in one clock epoch

With the bounded rate manifest and nanosecond gate, add
`--diagnose-shared-clock-rate` to ask whether one rate per clock/epoch
could keep every eligible pair inside the declared physical delay band.
The diagnostic keeps only matched same-condition pairs with strict forward
order and a bounded rate for their shared, resolved clock/epoch. Excluded
matched pairs are counted separately, never deemed valid.

Each eligible pair constrains the rate using its full possible tick-delay
window and the fixed physical band. Exact closed interval intersections
distinguish an individually impossible pair, individually possible pairs
with **no** common rate, one or more common rates but no robust certificate,
and robust support for all certified rates and all included tick intervals.
For example, exact tick delays 2 and 6 each can span 1–2 seconds under a
1–6 ticks/s rate envelope. The first needs at most 2 ticks/s and the second
needs at least 3 ticks/s; therefore their shared clock cannot satisfy both.

This opt-in report never turns a failed conservative gate into a pass.
It assumes a common constant rate within the declared clock epoch, and
does not infer a rate, clock drift, or physical history.

### Test whether centered gain transfers to a held address

Opt in with `--diagnose-adc-centered-gain-transfer`. Hold out one complete
address at a time. Fit one slope of signed ADC-code change on initial code
after centering both within each *other* address. Use those same training
addresses to estimate one ordinary mean signed offset. At the held address,
the gain model predicts the training offset plus the training slope times
the held lane's initial code minus that address's initial mean. Only the
held initial codes, never the held final codes, enter its forecasts.

Compare exact squared errors against the same training offset without a
slope, and against persistence (zero change). Report pairwise address
wins/ties/losses on the same supported lanes, not a pooled ratio or proof of
improvement. Addresses without any within-address initial variation in
training are unsupported for all three comparisons. A flat held initial
profile remains supported if training varies, and then gain and offset tie.
For example, two addresses with opposite slopes can each be fit perfectly
in isolation yet the cross-address gain can lose to offset at both.

This diagnostic is opt-in, reports aggregates, and leaves capture admission
unchanged. Predictions are not clipped to accepted codes; a descriptive
held-address comparison neither estimates physical gain nor validates a
different chip or acquisition.

### Test offset transfer at the nearest declared elapsed time

Use `--diagnose-adc-elapsed-offset-transfer` on a two-read capture to
compare three forecasts on the same complete held addresses and lanes:
the lower median signed ADC-code change from the nearest elapsed-time
training addresses, the lower median from all other addresses, and
persistence (zero change). An exact time match takes precedence.
When two different times are equidistant, pool **every** address at both
times before taking the median. Decimal time differences are exact;
neither file order nor numerical address breaks a tie. The held address
never contributes a change to either fit.

The report separates exact matches, one or two nearest interior times,
and held elapsed times below or above the training range. Out-of-range
times still use the nearest training time, not linear extrapolation.
All three error totals and paired address wins/ties/losses use the same
scored lanes. A one-address capture has no donor and reports null errors,
not zero. This diagnostic leaves admission unchanged, does not clip code
forecasts, and does not verify timestamps, infer a physical timing effect,
or measure transfer to a different capture or chip.

### Require a predeclared elapsed window with distinct donor support

Use `--adc-elapsed-window-offset RADIUS_SECONDS MIN_ADDRESSES` to compare
an elapsed-local offset forecast with pooled offset and persistence on the
same full set of lanes at each supported held address. Choose the radius
and inside-address minimum before inspecting code changes. Every unique
other address within the **closed** elapsed-time window contributes all its
lanes to the local lower median; the pooled lower median uses every other
address. Radius zero requires exact elapsed-time agreement. Window boundaries
use exact decimal differences rather than rounded elapsed-time subtraction.

An address is scored only if its inside donor count reaches the declared floor
and at least one other address falls outside the window. Otherwise the report
still counts the address and every lane, distinguishing an insufficient
inside roster from an otherwise adequate window that includes every donor.
If both conditions fail, insufficient inside support takes precedence.
The outside condition only ensures the donor sets differ, not that their
medians or errors differ. No matched-time fallback, clipping, capture
admission change, or prediction of physical timing effects is implied.

### Compare interpolation only within a two-sided elapsed bracket

Use `--adc-elapsed-bracket-offset MAX_SIDE_GAP_SECONDS` to test linear
interpolation rather than assume a nearest neighbor is sufficient. Freeze the
positive maximum side gap before inspecting code changes. For each held address,
choose the closest strictly earlier and strictly later donor time, and require
each gap to be at most the declared limit. An exact-time match is not a strict
side. Use all addresses and lanes at each side's time for lower median code
changes; interpolate between the two offsets by their exact elapsed distances.
Insufficient brackets never produce an extrapolated prediction.

On the identical supported lane roster, compare against the nearer of the same
two donor times (pool both complete time buckets on an exact tie), a pooled
lower median using every other address, and persistence. The held address never
enters any fit. Report missing-side and over-limit groups separately, with the
original full lane denominator split into scored and unsupported counts. Paired
address comparisons use exact rational absolute loss; aggregate loss sums are
floating-point approximations of the same absolute losses. The diagnostic uses
ADC codes, does not clip forecasts, and is not proof of a timing mechanism or
transfer to another capture.

### Stress elapsed bracket support under deletion of one donor address

Add `--diagnose-adc-elapsed-bracket-deletion` to the bracket command to
simulate omitting any single other whole donor address, without deleting or
altering input rows. Recompute the lower median of each affected time bucket;
if a singleton side disappears, use the next closest bucket on the same strict
side only when it is within the original closed maximum gap. The held address
is never included. A different address at the same time cannot supply a strict
side, but its deletion is included among the possible unchanged predictions.

The new receipt preserves the full denominator. It separates addresses without
an original bracket, those that lose support in at least one deletion, and
those with support under every deletion (with or without a change across the
resulting predictions). For robust addresses, it reports the largest exact
range of forecast offsets across their deletion scenarios as an integer or a
rational string, or null when there are no robust addresses. This is a finite roster
sensitivity diagnostic, not a confidence interval, independent validation, or
a claim about future time gaps. The original bracket report is unchanged.

### Restrict both ADC comparison fits to strictly shorter elapsed durations

Use `--adc-elapsed-past-window RADIUS_SECONDS MIN_ADDRESSES` with a fixed
positive radius and minimum distinct local donor addresses. For a held
address at elapsed duration (t), the local fit uses the exact half-open
interval `[t - radius, t)`; the pooled comparator uses *all* strictly shorter
durations. Require at least one older donor outside the window so their fit
rosters differ. No equal-duration address is included in either fit,
regardless of its identity or CSV order; the whole tied block is scored
before it becomes eligible for any longer-duration address.

The three forecasts (local lower median, all shorter lower median, and
persistence) share the same supported lanes and retained full denominator.
The report separates insufficient local coverage from a missing outside
donor. All losses are in native ADC codes, with exact address-level comparisons
and no projection. Eligibility is entirely duration- and roster-based.
Elapsed duration is not an acquisition timestamp: this assesses duration
ordering only, not whether shorter-duration measurements were chronologically
available, a causal effect, calibration, or cross-capture transfer.

### Match the local and outside shorter-duration fit sizes

Add `--diagnose-adc-elapsed-past-matched` to the past-window command to
separate duration locality from donor-count changes. The new control uses
the nearest older addresses strictly outside the declared window, with
exactly one outside address for each local donor. Both fits use all 16
native lanes per address and the same lower-median estimator. If there
are too few older outside addresses, or the matching cutoff would split
an equal-duration bucket, the address is unsupported; neither address ID
nor lane outcomes are used to choose between tied donors.

The separate `adc_elapsed_past_matched` receipt retains all held addresses
as scored or unsupported. It reports errors against persistence and all
shorter donors again on exactly the matched subset, so denominators are
comparable. A difference on that subset is a locality diagnostic, not a
causal effect or evidence of chronological or cross-capture transfer.
