# Check RRAM status throughout an ADC aperture

A settled point status does not show that the read avoided compliance,
overrange, or unsettled states throughout its integration aperture.
When native timing and status streams are available, request both optional
sidecars on top of the same frozen pair/range plan and recorded point status:

```sh
python tools/preflight_rram_read_quality.py --plan planned_pairs.csv \
  --quality read_quality.csv --apertures integration_ticks.csv \
  --status-windows native_detector_intervals.csv
```

The aperture header is `pair,role,clock,epoch,start_tick,end_tick`, one row
per available aperture, with `early` or `late`. The status ledger has
the same columns plus `status`, and gives native diagnostic validity
intervals, not individual marker samples. Both use positive-width half-open
intervals `[start_tick,end_tick)` of nonnegative integral native ticks.
The instrument mapping must independently establish which intervals the
native flags cover; do not extend one good sample or stale status to claim
coverage. The original point-status and planned-range gate still applies;
if supplied, the profile gate also remains in effect.

For each declared aperture, require uninterrupted, non-overlapping
coverage by settled status on its exact clock and epoch. Adjacent intervals
meet exactly; a status window that only touches the aperture is outside it.
A fault or unknown window intersecting any positive-width subset, coverage
gap, conflicting timebase metadata for the same read, or overlapping
windows fails this gate conservatively. A read without an aperture stays
in the frozen pair denominator. Output adds per-pair nonexclusive reason
counts and a combined count, without labels or raw time values.

This check does not establish timestamp calibration, continuous coverage
from point samples, actual effect size, or retention eligibility. It
checks declared native interval evidence only. Legacy invocation and
output remain unchanged when the two sidecars are omitted.

## Optional early/late chronology gate

Add `--require-ordered-apertures` when the early and late integration windows
are meant to be separate, sequential samples measured in the same native
clock and epoch. This requires both sidecars. For half-open windows, the early
window may end exactly when the late window begins. Partial overlap, identical
windows, reversed non-overlapping windows, a missing sidecar row, or a different
clock or epoch cannot establish the required order. The tool does not compare
ticks across clocks or infer a synchronization transform.

The report adds a mutually exclusive `pairs_by_aperture_order` breakdown over
all planned pairs and one intersection count,
`pairs_matching_with_ordered_aperture_status`. The latter requires the existing
full-aperture status gate, including any required profile, **and** verified
native order. With the new option, exit 0 requires every planned pair to pass
that intersection. Without it, the report and exit rule do not change.

## Optional elapsed-aperture band

Chronology alone cannot certify that a pair measures a prescribed elapsed
age. Use `--aperture-elapsed-band-ticks MIN MAX` with both sidecars and
freeze the nonnegative, inclusive integer limits separately from the capture.
For apertures `[early_start,early_end)` and `[late_start,late_end)` on the
same clock and epoch, the possible late-minus-early ages are the open
interval `(late_start - early_end, late_end - early_start)` in tick units.
The effective read can occur between tick markers; the aperture midpoint
is not used as an assumed effective age. E.g., `[0,10)` followed by
`[105,115)` is ordered, but cannot certify the closed band `[100,110]`:
some compatible ages are outside it.

The output adds mutually exclusive `pairs_by_aperture_elapsed_band` counts
(`within_band`, `outside_band`, `ambiguous_band`, `missing_aperture`,
`incomparable_aperture_timebases`) over all planned pairs. An outside
interval whose unattainable endpoint just touches the band remains outside.
Exit 0 requires every pair to satisfy the full quality/range/profile checks,
non-overlapping native chronology, and the entire-band condition, counted
by `pairs_matching_within_elapsed_aperture_status`. The earlier options
and reports still apply unchanged when this option is omitted. The native
tick-to-physical-time calibration, actual weighting of the ADC integration,
and any physical retention eligibility need independent evidence.

## Optional ages from one write completion

A plausible early-to-late delay cannot distinguish a pair acquired at the
planned post-write ages from a pair shifted earlier or later together. To
gate both absolute ages, independently declare the write completion evidence
and preselect both age bands:

```sh
python tools/preflight_rram_read_quality.py --plan planned_pairs.csv \
  --quality read_quality.csv --apertures integration_ticks.csv \
  --status-windows native_detector_intervals.csv \
  --write-anchors write_completions.csv \
  --write-early-age-band-ticks 5 7 --write-late-age-band-ticks 9 11
```

The sidecar header is `pair,clock,epoch,start_tick,end_tick`, with at most
one row per planned pair. It declares a **closed** completion bound
`[start_tick,end_tick]` on the same native clock and epoch as both
read apertures. Equal start and end define an exact completion. A missing
row, incompatible timebase, invalid bound or unsupported gate options cannot
certify a pair. Each age band is closed with ordered nonnegative integer
limits. Input provenance must establish that the two reads refer to this
same write completion; this command does not infer episode links.

For one read `[s,e)` and age band `[a,b]`, the completion can yield some
valid read time precisely when it lies in `[s-b,e-a)`. The two reads must
share **one** possible completion, so their two completion-compatible
intervals must intersect the declared anchor together. For example, an
anchor `[0,6]` with early read `[6,7)` at age 5 and late read
`[14,15)` at age 9 admits each separately but neither jointly. Bounds use
native coordinates continuously between ticks; neither the aperture
midpoint nor an arbitrary completion instant is substituted.

The report distinguishes `jointly_impossible`, `ambiguous` (some but not
all compatible timing choices pass), `within_both_bands`, and missing or
incomparable evidence. Exit 0 requires every pair to pass the existing
full aperture status (including a required profile), native early/late
order, and both bands for **every** compatible completion/read time.
Any independently requested early-to-late band remains an additional gate.
The report includes counts only, no raw times. These are timing and status
checks, not proof of effective ADC integration weights, calibrated physical
time, retention behavior or write causality.
