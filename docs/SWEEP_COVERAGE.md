# Audit explicit sub-sweep coverage

Use this to qualify inputs before reporting a complete-sweep metric. Supply IDs
and ordinals from independent sequence metadata, not from the table width, a
voltage sort, or an export's nominal dimension metadata. For example, the
[B1500 abnormal stop procedure](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=332)
can advance the outer variable when a subordinate sweep ends early.

```sh
python tools/check_sweep_coverage.py plan.csv samples.csv --require-complete
```

The plan CSV header is `sub_sweep_id,expected_points,termination`. Use one row
per planned sub-sweep, including completely absent ones. The ID is a unique
nonblank string without whitespace or controls. `expected_points` comes from
the intended protocol and defines one-based ordinals. Termination is declared
from acquisition evidence: `completed`, `truncated`, or `unknown`. Neither the
presence of the last ordinal nor the count of exported rows proves completion.

The sample CSV header is `sub_sweep_id,ordinal,current_status,current_A`.
Point ordinals may appear in any file order but must be unique within the named
sub-sweep and lie within its plan. If independent acquisition metadata establishes
that CSV row order is the original acquisition order, add `--acquisition-order`.
This checks for strictly increasing ordinals within each sub-sweep, including
interleaved sub-sweeps, without sorting away a reversal. Skipped ordinals still
appear in the coverage report. The JSON field `acquisition_order_checked` is
true only when requested; a reversal then returns 2 without a report. Do not
use this check on re-sorted exports, or treat passing it as proof of provenance.

Current status is explicitly supplied:

- `observed`: qualified finite decimal current in A, including measured zero.
- `missing`: no current was supplied; the current field must be blank.
- `invalid`: a row was recorded but its current is disqualified.
- `unknown`: evidence is insufficient to establish that the current qualifies.

For `invalid` and `unknown`, the value may be blank, or may retain a finite
decimal for provenance. Those states never count as qualified observations.
Translate raw status flags before producing this input, retaining the original
export separately. This checker does not interpret instrument status codes.

The report separates absent ordinals (inclusive ranges), present rows with
missing/invalid/unknown current, and declared termination. It marks a block as
eligible for complete-sweep scoring only if acquisition is declared completed
and every planned ordinal has qualified current. The report does not compute a
metric or verify that the supplied identities and declarations are authentic.
It returns 2 for malformed input; otherwise 0 unless `--require-complete` is
set and at least one sub-sweep is ineligible (1, with the same JSON report).

### Bind an independently recorded plan

For confirmatory use, record the SHA-256 of the exact plan bytes before
samples or outcomes are inspected. Supply it with `--plan-sha256 HEX`.
The checker verifies the digest before parsing the same bytes and emits
`plan_sha256` only when verified. A shortened roster, a modified termination
label, or even a changed newline convention fails with exit status 2 and
no JSON. The digest pins the roster to the declared value; a digest computed
after editing the plan is not evidence of predeclaration. In particular,
if termination is only assigned at acquisition, a digest of that file
pins the resulting record, not the earlier timing of its design.

### Replay a specific acquisition export

Record the SHA-256 of the exact sample CSV at evidence capture and pass it
as `--samples-sha256 HEX`. Use both pins to bind a report to the specific
plan and sample byte streams. A value-only edit or a cross-sweep reorder
can leave the entire coverage report unchanged but cannot reuse the original
sample pin. A mismatched sample hash exits 2 with no JSON; a verified hash
is echoed as `samples_sha256`. Each pinned file is read once, hashed before
CSV parsing, and parsed from that same private snapshot. Large snapshots can
use temporary disk space. Neither digest proves the instrument generated
the file, that the export order is acquisition order, or that normalization
retained every raw field. Retain an independent acquisition log and the
associated raw-file pin if either claim is relevant.

Use `--sequential-plan-order` only when the original plan rows establish a
non-interleaved sequence. This option rejects samples returning to an earlier
plan row or reversing ordinals within a sub-sweep. Missing rows or entire
sub-sweeps remain explicit coverage gaps rather than shifting later rows.
Ordinary `--acquisition-order` still allows interleaved streams and checks
only each sub-sweep's ordinals. The stricter structural check neither proves
timestamps nor recovers the actual acquisition order of reordered exports.

### Audit adjacent observations without closing gaps

Use `--adjacent-current-coverage` to add an `adjacent_current_coverage`
section per sub-sweep. The planned pairs are `(1, 2), (2, 3), …, (N-1, N)`
within that sub-sweep only. Counts partition them into two, one, or no
qualified current endpoints. An observed zero qualifies. An absent row, or
a row marked missing, invalid, or unknown, does not. The report includes
inclusive maximal `observed_current_runs` (singletons included), sorted by
ordinal, independent of input row order. It never pairs over a gap or across
sub-sweeps; a one-point plan has no pairs. These are ordinal counts only,
not proof of uninterrupted timing, correct voltage alignment, or permission
to use a partial sweep in complete-sweep scoring. Eligibility is unchanged.

### Qualify separately specified point windows

Pass `--ordinal-windows windows.csv` with columns
`sub_sweep_id,first_ordinal,last_ordinal`. Each inclusive interval must be
inside the named plan; repeated triples are rejected, but overlapping windows
are allowed and counted separately. Supply an independently recorded
`--ordinal-windows-sha256 HEX` to bind the window specification; the
verified digest is echoed in the report. Select the intervals before
inspecting sample outcomes if using them to support a confirmatory metric.

The output `ordinal_windows` preserves input window order and counts
observed, missing, invalid, unknown and absent positions separately for each
window. It does not combine counts across overlapping intervals or convert
ordinal spans into elapsed time. Complete current coverage in a window does
not make a truncated, unknown, or incomplete sub-sweep eligible for
complete-sweep scoring. `--require-complete` still applies to the original
full sweep roster. No window report fields appear by default.

If a downstream analysis only needs those frozen intervals, add
`--require-complete-ordinal-windows` with both the window path and its
independently recorded SHA-256. This returns 1 with the report when any
window lacks an observed current at any ordinal (including absent rows),
and 2 without JSON on invalid input or a pin mismatch. Qualified zero
current counts as observed. The check is purely window coverage: passing
does not certify termination, observations outside the windows, or whole
sweep eligibility. Combine it with `--require-complete` to require both.

For a prespecified allowance of unavailable samples, use
`--min-ordinal-window-current-fraction P/Q` with the same hash-pinned windows.
For each window independently, require `observed × Q >= planned × P` (inclusive);
invalid, unknown, missing, and absent slots remain in the denominator. Overlap
does not pool evidence or allow a well-covered window to rescue another.
Status 1 gives the failing window identities in roster order; malformed or
unpinned inputs return 2. This can be stricter than a whole-sweep fraction
without claiming complete-window evidence.


### Audit a signed current band without changing eligibility

Supply `--observed-current-band=LOWER_A,UPPER_A` to count how many qualified
observed currents lie below, inside or above a declared signed interval in
amperes. Both endpoints are inclusive; exact decimal comparisons distinguish
near-boundary values that would round together in binary64. The report lists
the lowest planned ordinal on each side, regardless of export row order.
No aggregate or individual current values are disclosed by this diagnostic.
Missing, invalid, unknown and absent points are not counted in any band;
their separate coverage diagnostics remain available. This check deliberately
does not infer the analyzer's compliance status, reject a sweep for
out-of-band observations, or certify measurement uncertainty. Decide the
band independently before inspecting observations for confirmatory use.

Add `--adjacent-band-transitions` to distinguish a contiguous sequence of
qualified below/inside/above readings from repeated boundary transitions.
Within each sub-sweep it reports a directed 3×3 matrix (earlier ordinal as
row, later ordinal as column), including same-band pairs, plus the number
of unclassified planned pairs and the first ordinal pair whose band changes.
A pair requires two qualified currents at consecutive planned ordinals. It
never connects across missing, invalid, unknown or absent rows, or between
sub-sweeps. A direct below-to-above transition locates two observed endpoints;
it neither proves a continuous crossing nor estimates its timing. This is
a diagnostic only and leaves complete-sweep eligibility unchanged.

### Gate on contiguous intervals without qualified current

Use `--max-unqualified-current-run POINTS` to require a maximum number of
consecutive planned ordinals without a qualified observed current. A run can
include any combination of absent rows and present rows marked missing,
invalid, or unknown. A qualified observed zero breaks the run. Each sweep
reports the maximum length and the earliest inclusive range if tied; a fully
observed sweep reports zero and no range. The threshold is inclusive, and
an entirely unseen sweep has one run as long as its plan.

The option returns 1 on any violation (with JSON), separately from
`--require-complete` and its dependence on declared termination. Passing a
positive gap limit is not proof of full coverage, elapsed-time continuity or
eligibility for complete-sweep scoring. Set this limit before viewing data
if it is used as a prespecified input-quality criterion.

### Per-sub-sweep coverage floor

`--min-qualified-current-fraction P/Q` makes the CLI return status 1 when any
planned sub-sweep has fewer than `P/Q` qualified-current ordinals. Provide
integer `0 <= P <= Q <= 999999999` with positive `Q`; equality passes by exact
integer cross multiplication. The denominator is **all planned ordinals**,
not present rows. Only `observed` currents count, including observed zero.
Invalid policy syntax returns status 2 with no JSON.

The optional report contains the exact threshold and failing sub-sweep IDs
in plan order; it does not pool a poorly covered curve with better ones.
A passing floor does not establish complete coverage, correct termination,
or score eligibility. It can be combined with the full-sweep, pinned-window,
and contiguous-gap gates.

### Minimum contiguous qualified current

Use `--min-qualified-current-run POINTS` (1 through 999999999) when a
downstream method needs a contiguous block of observed current in **each**
planned sub-sweep. The report gives the longest count and earliest tied
ordinal interval (null if no current is qualified). Observed numeric zero
counts; an absent, missing, invalid, or unknown point breaks continuity.
An alternating sweep can pass both an aggregate fraction and a maximum gap
of one while having no usable two-point run. This gate does not bridge
gaps, guarantee elapsed-time continuity, or grant complete-sweep eligibility.
A failed threshold gives status 1 and retains the JSON report; malformed
thresholds give status 2.

Use `--require-observed-current-band` with an independently declared
`--observed-current-band=LOWER_A,UPPER_A` to require at least one qualified
current in every sub-sweep and no observed excursion outside the inclusive
signed band. It emits `observed_current_band_gate` with separate ordered
lists for sub-sweeps with no qualified current and those with observed
excursions; existing band counts give the first offending ordinals.
Exit status 1 preserves the report on failure; no band declaration is a
configuration error (status 2). Passing is about observed samples only:
it neither proves acquired-but-unobserved points were in-band nor confirms
instrument compliance, full coverage, or a completed sweep. Combine it with
coverage or completion gates when both kinds of evidence are needed.

`--max-adjacent-current-step-a AMPS` independently tests whether each
sub-sweep has at least one pair of consecutive ordinals with both currents
observed, and their maximum absolute difference is at most the inclusive
nonnegative limit. It reports the count and earliest maximum pair, with
exact rational strings for the signed later-minus-earlier and absolute
values. Uses only observed values, does not bridge invalid or missing
points, and does not prove sweep completeness. Inputs used by this option
are bounded to 80 decimal coefficient digits and effective exponent in
±300. Missing pairs or excess steps return 1 alongside JSON; invalid
configuration or unsupported numeric extent returns 2. An ordinal step
does not measure elapsed time, rate, device switching, or compliance.
