# Compare two predictors on a fixed planned roster

Use `tools/paired_planned_mae.py` when both predictors return a value for
every planned slot but some outcomes are not known exactly. Freeze the
paired roster and record its SHA-256 **before** inspecting outcomes. The
tool checks bytes against the recorded hash; it does not establish when
the roster or design was produced.

Example roster (invented numbers, one device):

```csv
device,slot,prediction_a,prediction_b
device-01,1,2,5
device-01,2,1,3
```

Example outcome file:

```csv
device,slot,status,value,lower,upper
device-01,1,observed,2,,
device-01,2,interval,,1,2
```

Run the following with the independently recorded digest:

```sh
python tools/paired_planned_mae.py roster.csv outcomes.csv \
  --roster-sha256 YOUR_RECORDED_SHA256 --margin 0.1
```

UTF-8 CSVs with optional BOM are supported. Device and slot IDs are exact
strings. Every roster key must appear exactly once in each file.
Predictions and tolerance must be finite decimals (scientific notation
accepted); both models and the margin use the outcome's units.

| Status | Value fields | Meaning |
| --- | --- | --- |
| `observed` | `value` only | Exact target observed. |
| `interval` | `lower`, `upper` | Both finite; closed, externally justified interval. |
| `missing` | all blank | Target exists; its value is unrestricted. |
| `undefined` | all blank | The protocol does not define a target for this slot. |

The example returns `bounds_exact: ["-5/2", "-3/2"]` and `A_BETTER`.
The contrast is `MAE(A) - MAE(B)`, with equal device weight and equal
weight over each device's **planned** slots. On each slot the paired
absolute-loss difference has endpoint extrema on a closed interval.
Without an outcome constraint, its extrema are ±the gap between the
predictions. Exact fractions are emitted as JSON strings. A model only
wins if the full interval lies strictly beyond the margin. An undefined
target withholds the full contrast instead of silently reducing its
denominator; coverage remains available overall and by device. Invalid
inputs return exit 2 without emitting a result.

These are fixed-roster bounds, not a confidence interval. Their endpoints
are sharp when row outcomes can reach their extrema independently.
Cross-slot restrictions may tighten the bounds, but the tool neither
assumes nor verifies such restrictions. It does not fit any model or
validate the physical interpretation of an outcome, archive measurements,
or establish performance on a different device population.

For diagnostics, `device_bounds_exact` reports the two exact bounds for each
individual device, with that device’s original planned slot denominator. A
device with an undefined target gets `null`; other device summaries are still
reported, but the overall planned-roster contrast stays undefined. These
diagnostics let you locate where a narrow pooled result hides opposing devices.

Use `--leave-one-device-out` to see whether the decision depends on a single
device. The primary result and its denominator do not change. Each entry in
`leave_one_device_out` answers a different question on a subroster, keeping
all planned slots for every remaining device, the same strict margin, and
equal weight per remaining device. A reported winner only after dropping
a device does not certify a winner on the original roster. In particular,
dropping the only undefined device can make its subroster computable without
making the primary result computable. A single-device roster returns
`EMPTY_SUBROSTER` with no bounds for that omission.
