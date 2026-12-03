# Read a tagged EasyEXPERT export without touching the instrument

For a **previously saved** result, use EasyEXPERT's Text File Export settings:
select **By Row**, enable **Tag information**, retain **Data names**, and enable
**Data units** and **Size** so the file declares its units and dimensionality.
Set **Quotation** to **Double quotes** (not Single quotes). This reader is specifically for the
tagged layout in [Keysight EasyEXPERT User’s Guide Vol. 1, Table 1-14][ee],
not the ordinary “As CSV” command or an arbitrary instrument CSV. Keep the
original export and any separate setup/identification file unchanged.

```sh
python tools/read_easyexpert_tagged.py my-export.txt --delimiter tab > tagged-review.json
```

Use comma or tab explicitly. Both the tagged reader and the I–V converter
accept UTF-8 (with or without BOM) or UTF-16 with a byte-order mark. Records
containing NUL characters are rejected, including in unused channels and
setup metadata. The reader accepts one
linear tagged result, lists declared dimensions and units, and retains source
line positions, sample order, blank cells, and the exact parsed text. A sparse
calculated scalar must not remove an otherwise usable sweep row. Populated
cells beyond a column’s declared Dimension1 are rejected; blank padding,
missing points, and undeclared sizes are still permitted. Blank units
are unknown. Multiple result blocks, unlabeled/By Column data and declared
multidimensional sweeps are rejected. This intentionally does not infer file
format from the extension, choose the measured vs commanded channel, decode
point-level status, or infer physical device/calibration identity. Verify the
channel setup and these identities separately, and save the non-public raw
record with its metadata.

For an alignment review, run the tagged reader with `--structure-only
--coverage-runs`. This reports closed, one-based runs of blank **Data Value**
record ordinals per channel, without serializing sample or setup values. For
example, `[[2, 4], [7, 7]]` denotes blank records 2–4 and 7. These are not
physical line numbers; a quoted multiline field remains one record.
Blank padding in a longer auxiliary vector and declared positions without
a record stay in their separate counts. Undeclared vectors use the
existing tagged block as scope; the result does not establish completeness.

When the saved setup independently identifies a **measured terminal voltage**
and a separate command vector, opt in to preserving both:

```sh
python tools/normalize_easyexpert_iv.py my-export.txt normalized.csv --delimiter tab \
  --voltage Sense --current Current --commanded-voltage Force
```

Use the exact real Data Name labels in place of these examples. In this mode
`voltage_V` is the selected measured terminal voltage; the extra
`commanded_voltage_raw`, `commanded_voltage_unit`, and `commanded_voltage_V`
fields preserve the independent command. The command must declare a supported
voltage unit and the same Dimension1 as the selected record extent. Blanks
remain blank and are never filled from the other channel. This does not
verify the user's channel designation, sense location, compliance or clock.
Without the option, the normalized fields and their interpretation are unchanged.

If the saved setup also identifies a pointwise time channel for the same
declared record extent, add `--time-channel Time --terminal-minus-command`
to append `terminal_minus_command_V` (measured terminal minus command, in V).
The difference is an exact decimal subtraction, emitted only when both
voltages and the selected time are present on the same row. It does not
require a current observation, fill gaps, interpolate, align separate time
bases, or infer compliance. Repeated times remain in their original order.
A difference the workbench cannot represent as a finite nonzero value
fails conversion rather than publishing a partial export or a rounded zero.

If analysis requires a complete, strictly increasing pointwise clock,
add `--require-complete-increasing-time` with `--time-channel`. This
checks every selected record, even one with blank voltage/current. It compares
timestamps exactly as decimals before downstream plotting; ties, backward
steps and blank times stop conversion without publishing a CSV. It accepts
a signed pre-trigger timestamp and does not infer the clock's origin,
resolution, or whether independently recorded clocks can be aligned. Omit
this option when preserving a recorded timer reset or repeated timestamps.

For a frozen import where the positional extent must be explicitly declared,
add `--require-declared-extent`. Every selected channel (including an optional
status vector) must declare the same Dimension1 as the selected voltage.
Unselected longer vectors do not alter the selected extent. A blank on an
existing row stays blank, while a missing declared tail is rejected rather
than fabricated. This verifies the tagged roster declaration only; it does
not establish pointwise timing, signal role, or acquisition completeness.
Without this option the backward-compatible extent rules still apply.

[ee]: https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=165

### Pointwise time continuity

For a predeclared sampling continuity check, add
`--time-channel Timer --max-pointwise-gap-s 0.001`. This requires complete,
strictly increasing timestamps on all selected records and rejects any
adjacent gap greater than the bound (in seconds; equality passes). A selected
record with blank voltage/current still participates in the clock check.
The gate compares exact decimal times after the unit conversion, including
times that would coincide in a binary64 plot, and reports the physical
record lines on failure without publishing a partial CSV. Padding outside
the selected records is not part of the clock. This is not a check against
a scheduled start/stop time or an inference about missing measurements.

For a predeclared minimum observation span, add
`--time-channel Timer --min-pointwise-span-s 0.002`. This independently
requires at least two selected records, with a complete strictly increasing
clock, and checks that the exact last timestamp minus the first is at least
the bound in seconds. Equality passes. A short export can pass the adjacent-gap
gate yet fail this span gate; combine both when required. This checks the
selected record clock only, not a known clock origin, planned schedule, or
instrument completion.

### Paired terminal/command comparison

For an independently specified tracking criterion, add
`--commanded-voltage Force --time-channel Timer --max-terminal-deviation-v 0.01`
(the bound is an example, not an instrument setting). This requires both
voltages and a timestamp on every selected record. After exact SI conversion,
`abs(measured - commanded)` must be at most the declared bound; equality passes
and a zero bound requires exact agreement. Missing pairs and violations stop
conversion before publication and report the physical ending line. Missing
current on an existing timed pair does not drop it from the check, and
unselected auxiliary padding does not add pairs. The check alone does not
require monotone time or append new columns; choose the clock options and
`--terminal-minus-command` independently if needed. A passing numerical
comparison does not establish that the channel roles, origin, or hardware
setup were correct, and does not identify compliance.

### Optional first/last measured-read comparison

Use `--max-endpoint-voltage-difference-v` and
`--max-endpoint-current-difference-a` together with `--time-channel` only
when the acquisition design placed the two comparable measured reads at
the first and last selected I/V records. Both limits are nonnegative, in
SI units, inclusive, and evaluated exactly on the signed readings, not
their magnitudes. This requires at least two records, a complete strictly
increasing selected clock, and measured voltage/current at both endpoints.
Missing interior I/V stays missing; auxiliary tail rows are not selected.
A mismatch or missing measurement prevents CSV publication. A pass shows
that the recorded endpoints agree within the declared limits; it does not
establish shared device state, absence of intervening drift, comparable
sense configuration, or reliable readings at other times.

For a source whose pointwise status vocabulary and role were independently
verified, combine `--status STATUS --require-declared-extent` with repeated
`--allow-status-token TOKEN` to require an admitted value at every selected
record before publishing CSV. The token comparison is exact: no case,
whitespace, or numeric normalization. Blank and unlisted statuses reject the
whole conversion, with the source line but not the rejected value in the
error. Auxiliary-only tail rows are outside the selected extent; blank I/V
values within admitted rows are still preserved. No default vocabulary or
instrument status-bit interpretation is assumed. This is an admission
criterion supplied by the caller, not proof of absence of compliance or
other instrument conditions.

## Offline Quick Test receipt reconciliation (Auto Record scope)

`python tools/audit_local_export_receipts.py bundle.json` checks a small
declared evidence bundle with four arrays: `planned` (attempt_id, mode:
classic/application, expected_result_count: positive integer), `observed` (attempt_id, status: completed/failed),
`results` (result_id, attempt_id, record_id), and `exports` (result_id, kind:
native/csv, file_name, sha256). Use original opaque IDs from a verified
external attempt roster, not parsed basenames. The two projected formats are
a user-declared obligation for this audit, not a promise of simultaneous
vendor auto-export. Names are portable flat ASCII names with no accepted
case-insensitive collisions. SHA-256 values are declarations (the tool
does not open or hash the payloads).

A completed Classic invocation needs one result and one record. A completed
Application invocation may have several results in one workspace record.
Freeze the expected count before collection; without it, omitting both a
logical result and its paired exports would go undetected.
An approved explicit manual export can supply a second representation of
the same saved result. Unreported or failed planned attempts, missing
receipts, and count discrepancies remain in the output and produce status
1. Ambiguous identities and invalid manifests return 2. A complete ledger
returns 0. These checks do not establish execution order, exact waveform,
or callback-to-durable-file timing.
In particular, a Quick Test conversion from a Tracer preset can drop source
settings; verify the actual protocol independently.
[Keysight EasyEXPERT guide, records and export](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=51).

### Freeze logical result identities as well as counts

The offline receipt gate can require `expected_result_ids` on every planned
attempt. List the operator-assigned, pre-acquisition logical result identifiers,
not workspace-generated record IDs or filenames. Identifiers are case-sensitive,
globally unique, and the list length must equal `expected_result_count`.
Count-only manifests still work; mixing count-only and identity-bound attempts
is rejected. A same-size substitution now reports both the missing planned ID
and the unexpected observed ID, even if both export formats exist.

For a separate pre-acquisition pin, hash the UTF-8 canonical JSON of the
**planned array only**: sort rows by `attempt_id`, sort each
`expected_result_ids` list, then serialize with Python
`json.dumps(plan, sort_keys=True, separators=(",", ":"))` (no newline). Save that
digest separately before collection and pass it to
`tools/audit_local_export_receipts.py MANIFEST --expected-result-plan-sha256 SHA256`.
The reported digest is useful for comparing or recording the exact plan but
does not establish when it was created. Neither the roster nor the pin proves
source data authenticity, export contents, or independent acquisitions.

### Check an exported command against the frozen recipe

A measured voltage close to the exported command does not show that the
correct recipe was used: both can agree on the wrong interior setpoint.
Before acquisition, save a separate comma CSV with an exact
`index,planned_command_V` header and one signed voltage in volts for each
zero-based planned record, in order. Archive its raw-byte SHA-256 separately.
For example, three planned commands could be:

```csv
index,planned_command_V
0,-0.125
1,0
2,-0.125
```

```sh
python tools/normalize_easyexpert_iv.py my-export.txt normalized.csv --delimiter tab \
  --voltage Sense --current Current --commanded-voltage Force --require-declared-extent \
  --command-plan planned.csv --command-plan-sha256 "$FROZEN_PLAN_SHA256" \
  --max-command-plan-error-v 0.0005
```

The plan must contain exactly the selected extent, including repeated
setpoints. Every exported command must be present and within the inclusive
absolute tolerance after unit conversion. Rejection publishes no normalized
CSV and does not change the raw export. This checks command values by original
record ordinal; it neither matches by nearest voltage nor certifies the
measured terminal voltage, physical timing, or absolute sample identity.
If the frozen recipe cannot be mapped to the actual exported ordinal (for
example, because a mode skips planned slots), do not use this as an
alignment substitute. Use `--source-sha256` to separately pin the raw export
and the measured-voltage and timing gates when those checks are required.

### Check that populated channels coincide on the same rows

Marginal counts can hide nonoverlap: if voltage exists only on rows 1–2 and
current only on 3–4, both channels have two values but there is no complete I/V
pair. Inspect joint structure without serializing readings:

```sh
python tools/read_easyexpert_tagged.py my-export.txt --delimiter tab \
  --structure-only --coverage-runs --paired-coverage Sense Current
```

Each `--paired-coverage LEFT RIGHT` names two distinct exact Data Name labels;
repeat it for other pairs. The four mutually exclusive counts (both,
left only, right only, neither) describe existing rows within both channels'
known extents. Without a declaration, that channel's presence inside observed
rows is still reported, but the expected number of absent common rows stays
unknown. With both declarations, `common_declared_slots_without_rows` reports
unobserved common slots separately from existing rows with blanks. Longer
auxiliary vectors beyond the common extent do not inflate the counts.
With `--coverage-runs`, incomplete pair runs use closed one-based Data Value
row ordinals, not physical file line numbers or timestamps. Presence is
nonblank text, not numeric validity, synchronization, calibration, or evidence
that a declared but unobserved slot was measured.

For bounded uncertainty in one **constant** shunt resistance, replace
`--shunt-resistance-ohm` with both `--shunt-resistance-lower-ohm` and
`--shunt-resistance-upper-ohm` in ohms. Freeze both positive inclusive bounds
and the residual tolerance independently. The tool intersects those bounds
with the exact feasible resistance interval from each signed
`|V_high - V_low - R * I| <= tolerance` row. A zero-current row requires a drop
within tolerance but gives no additional resistance constraint. A capture can
fail even if each row in isolation fits a resistance in the predeclared range:
the same value must fit every row. Exact boundary touches are accepted. This is
an existential consistency check, not proof all resistances fit, a resistance
estimate, or a calibration. It does not add fields to the normalized CSV.

### Bound the observed same-row terminal power magnitude

When the selected voltage and current are independently known to be the aligned
measurements for the same terminals, use `--max-sample-abs-power-w LIMIT` with
`--require-declared-extent` and `--require-complete-iv`. This fails rather than
publishing a normalized CSV if any selected sample's exact SI product
`abs(voltage_V * current_A)` is strictly above the inclusive nonnegative watt
limit. For example −20 mV and +2 µA yield a magnitude of exactly 40 nW, regardless
of the sign convention. A blank value is not zero. Auxiliary rows outside the
declared selection are not counted.

This is a check of recorded sample products. It does not establish voltage/current
alignment, peak power between samples, average power over an aperture, total
energy, heating or instrument compliance. The limit must be chosen independently
of the capture being checked.

### Bound recorded terminal voltage variation across the selected sweep

Use `--max-terminal-total-variation-v LIMIT` with
`--require-declared-extent` and `--require-complete-iv` to reject output when
the sum of adjacent absolute voltage differences exceeds a frozen,
nonnegative limit in volts. The check is exact and inclusive. At 0, 20,
and 0 mV, the recorded total variation is 40 mV, not the zero first-to-last
difference. This can flag excessive recorded backtracking even when the
endpoint and pointwise voltage limits pass. A complete single-row selection
has zero adjacent variation; auxiliary rows outside the selection are not counted.

Choose the limit independently and account for intended reversals, sampling
density and noise. This is an ordered-record statistic, not slew rate, a
bound on excursions between samples, a clock check, or proof of the physical
terminal trajectory. The normalized output has no new fields.

### Bound adjacent recorded voltage change per unit time

With a declared same-capture time channel and a complete selected I/V roster, add
`--max-terminal-secant-v-per-s 10` together with `--time-channel`,
`--require-declared-extent` and `--require-complete-iv`. This rejects any adjacent
record pair whose absolute recorded voltage difference exceeds 10 V/s times its
positive timestamp difference. It uses exact declared SI conversions, allows
equality, requires at least two rows and rejects missing or non-increasing
timestamps without sorting or filling. The gate does not alter output columns.

For the same recorded sequence 0 → 20 → 0 mV, samples at 0, 2, and 4 ms pass this
bound; at 0, 1, and 4 ms they fail even though the cumulative voltage change is
unchanged. This is a sampled secant check, not an upper bound on instantaneous
slew, an inferred intersample waveform, a hardware-limit check, or a link between
distinct timebases.
