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
