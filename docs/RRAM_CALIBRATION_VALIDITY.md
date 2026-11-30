# Declared RRAM read calibration validity

`tools/preflight_rram_calibration_validity.py` audits each independently
planned read against linked calibration scope and UTC validity metadata.
The base roster columns are `read_id,instrument,channel,measurand`.
Use `--require-recorded-range` to require a final `range` column in each
of the evidence and certificate CSVs. That mode checks calibration scope
for the **recorded** range, not adherence to an independently declared
measurement configuration.

For a frozen same-setting comparison, also supply
`--require-planned-range` and a final `expected_range` column in the
roster. This implies recorded-range checking. All three declarations use
the same instrument-specific identifiers; they are compared exactly.
Never copy the recorded range into the roster to satisfy the gate. A
certificate may cover both R1 and R2, but a read planned for R1 and
recorded on R2 is classified as `recorded_range_differs_from_plan`,
rather than valid, even when R2 itself is calibrated. Unknown (in any
case) is not a valid expected range. No log entry or an explicitly
unknown recorded range does not count as a match. As in the base mode,
each read has a single status; missing or incompatible certificate scope
is reported before range checks, then exact range coverage, then time
validity or withdrawal. All planned reads remain in the denominator.

```sh
python tools/preflight_rram_calibration_validity.py \
  --roster planned.csv --evidence logged.csv --certificates scope.csv \
  --require-planned-range --capture-time-bounds --withdrawals withdrawn.csv
```

A match only checks metadata. It does not authenticate a calibration,
prove the instrument achieved its declared setting, establish physical
read eligibility, or rule out unlogged autoranging between samples.

## Exact subsecond UTC metadata

The default accepts whole UTC seconds. If the original scope, capture or
withdrawal metadata includes fractional UTC seconds, add
`--subsecond-utc`. Every UTC timing field then accepts either whole
seconds or 1–9 ASCII decimal digits between the seconds and `Z`
(for example, `2024-02-29T23:59:59.000000001Z`). Offsets, leap-second
spellings and precision finer than a nanosecond are rejected rather than
rounded. A read at the exact start qualifies; one at the exact expiry or
effective withdrawal does not. With capture bounds, the full closed
interval must fit inside the half-open validity period. Pass the reported
precision or independently certified bounds; this option does not assign
more precision to the source clock or certify its agreement with UTC.

### Keep retrospective validity separate from decision-time availability

A certificate can cover the physical capture window but only reach the
evaluation process later. Opt in with both `--certificate-receipts` and
`--decision-receipts`, using independent records from the actual receiving
process, not a certificate's valid-from date or file modification time:

- certificate receipt CSV: `certificate,available_earliest_utc,available_latest_utc`
- evaluation decision CSV: `read_id,decision_earliest_utc,decision_latest_utc`

Receipt and decision intervals are closed. Availability is proven only
when the receipt's latest time is strictly before the decision's earliest
time. If receipt's earliest time is at or after decision's latest time,
availability is ruled out. Otherwise ordering is ambiguous. An exact tie
is not evidence that the decision had the certificate. Use `--subsecond-utc`
for fractional seconds in either manifest. The original validity counts
remain unchanged; the opt-in report also counts availability statuses
and the intersection of time-valid and guaranteed-available reads. An
incomplete intersection produces exit status 1, while a malformed or
unpaired declaration is status 2. Without these options the original
behavior and report shape are unchanged.

This gate only tests a declared certificate artifact's availability.
It does not establish use, receipt authenticity, or when an eventual
withdrawal was learned; the original effective-withdrawal rules continue
to govern retrospective validity.
