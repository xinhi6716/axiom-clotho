# First threshold crossing on a future registered grid

`clotho predict-iv-affine-first-crossing --input examples/iv-affine-first-crossing/query.json --out new.json`

**Question.** Which registered acquisition could first report a device value
at or above the frozen threshold? Could the entire grid finish without a hit?
The answer is an exact set of indices, not an enclosing index interval, a fitted
crossing voltage, or the earliest *continuous-time* crossing. Equality counts
as a hit. Array order is acquisition order; a return sweep may revisit a voltage
under a different, independently identified acquisition.

**Synthetic example.** The gain is in [1,2], offset is zero, and the threshold
is 3/2. At the three planned knots the reports are `g, g, g+1/2`. The first
hit is index 0 or 2; 1 and “never” are impossible. Reusing the same calibration
set but picking a different parameter pair at each knot admits the spurious
index 1. This is a deterministic counterexample, not measured device accuracy.

## Inputs known at issue

The schema is `clotho.iv-affine-first-crossing-query.v1`. Every number in a
hard box is a rational `[signed_i64_numerator, positive_i64_denominator]`;
boxes contain ordered inclusive endpoints. Offset, latent and threshold must
use the device-report unit; reference and gain must give the same unit on
multiplication. The independent gain box is strictly positive.

- `same_transfer_qualified`: the same deterministic gain and offset apply to
  the historical device/reference comparison and all planned events.
- `joint_hard_boxes_qualified`: at a fixed gain and offset the latent/reference
  sets are **jointly attainable Cartesian boxes across events**. Correlated
  trajectories, stochastic confidence bands and unknown shared errors cannot
  be supplied as independent hard boxes.
- `independent_calibration_qualified`: the supplied prior rectangle comes from
  separate calibration, not from the future device reports. `rows: []` uses
  this explicit rectangle, never an inferred or unbounded default. With earlier
  rows, each has `id, voltage, acquired_tick, received_tick, device, reference,
  latent` and tightens the same prior.
- `registered_ordered_grid_qualified`: a pre-issue record fixes threshold,
  roster, order, identities and target ticks on a common time base. Each knot
  has `id, voltage, available_tick, target_tick, reference, latent`; no future
  observed device value, real crossing label or subsequent sample is accepted.
- `matched_voltages_qualified`: certify matched sampling/readout conditions
  and identities, including the branch/history when the same voltage recurs.
  Supplying different strings is not proof that records are distinct.

`calibration_ready_tick` and `grid_ready_tick` are strictly before `issue_tick`.
Each row satisfies `calibration_ready_tick < acquired_tick <= received_tick <
issue_tick`. All future boxes are available **before** issue, all target
ticks follow issue and are strictly increasing in the supplied array.
Calibration and knot IDs must be jointly unique. Bounds: 0–24 rows, 1–48 knots.
Missing top-level inputs, false qualification and ineligible clocks return
`hold` with null results; malformed active boxes/IDs, unknown fields/options
and excess sizes are refused. A contradictory prior returns `incompatible`,
not “never.” Query files are read without modification and output must be new.

## Derivation and certificates

For feasible parameters $(g,b)$, knot i can report any
$D_i\in[L_i^-+gR_i^-+b,\;L_i^++gR_i^++b]$. Each earlier calibration row
requires its device interval to meet this interval; equivalently

```text
D_lo − L_hi − g R_hi ≤ b ≤ D_hi − L_lo − g R_lo .
```

For a first hit at j, intersect this single calibrated region with the strict
upper edges `b < c − L_lo[i] − g R_lo[i]` for **all** i<j and the closed
lower edge `b ≥ c − L_hi[j] − g R_hi[j]`. “Never” uses all strict upper edges.
The limits allow negative reference bounds because gain is positive. Eliminating
b pairs each lower edge against each upper edge to clip one rational gain
interval, preserving open endpoints and excluding open singletons. Every surviving
slice has a rational point: take the midpoint of the gain interval, then the
midpoint of the vertical offset slice. This also works when the calibration
set is a point or line. No floating tolerance or boundary sampling is used.

`first_indices` gives the zero-based feasible hit indices in registered order,
and `never_possible` is separate. `knot_order` gives their identities, voltages,
and target ticks. `witnesses` gives one exact `gain_cf,offset_cf` per
attainable first index and, when applicable, one with `first_index:null` for
never. The pair fixes all knots in that outcome: choose each earlier knot's
lower limit, choose the hit knot's upper limit, and choose any allowed later
value. For each past calibration row choose any value in its nonempty
intersection. CF representation: `[negative,[binary_partial_quotients...]]`
encodes the sign and ordinary finite simple continued fraction of the magnitude.

`independent_first_indices` and `independent_never_possible` are a matched
control: **same** calibrated feasible polygon, **same** knot boxes, **same**
strict inequalities, but freely reselect the pair at every knot. The control
is not a valid witness for a common-instrument trace. Neither result establishes
a physical SET/RESET, a mechanism, ordering between knots, a probability, or
generalization to another device. No held labels enter either predictor.
