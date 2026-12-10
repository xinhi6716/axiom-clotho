# Joint reference calibration in the native CLI

See [future points, buffered decisions, and ADC codes](RUST_FUTURE_POINT_AND_CODES.md) for three distinct timing and observation contracts.

A reference constrains the same unknown drift trajectory as the target, rather
than supplying an independent prediction. These workflows use hard bounds,
not a confidence level. They do not qualify an instrument, establish a
physical drift rate, or certify new-lot I–V accuracy.

## 1. Plan a finite set of reads

Suppose the five knots are at `[0, 1, 3, 4, 10]`. Let `d[i]` be the change
between consecutive knots and let the start voltage be zero. Constrain the
total change to zero and each increment by its given cap. The target is the
voltage at 4 s. Compare two exact references: A is the value at 1 s, and B
is the finite mean of the values at 1 and 3 s. B is **not** a continuous boxcar.

Save this as `design.json`:

```json
{
  "schema": "clotho.iv-finite-reference-fusion-query.v1",
  "caps_v": [1, 2, 1, 6],
  "end_change_v": 0,
  "target": [1, 1, 1, 0],
  "target_offset_v": 0,
  "assumptions_qualified": true,
  "rows": [
    {"id":"A","coefficients":[1,0,0,0],"raw_offset_v":0,"error_v":[0,0]},
    {"id":"B","coefficients":[1,0.5,0,0],"raw_offset_v":0,"error_v":[0,0]}
  ]
}
```

```sh
cargo run --manifest-path rust/Cargo.toml --locked -q -p clotho-cli -- \
  design-iv-finite-reference-fusion --input design.json --out design-result.json
```

With no rows, A alone, B alone, and both, the worst conditional target widths
are respectively **8, 6, 4 and 2 V** in this synthetic example. Both reads
determine the knot at 3 s via `2B-A`, leaving ±1 V of possible next increment.
The joint result is narrower than choosing the tighter of the two marginal
widths. `increments_cf` holds two original witnesses that yield the
**same** `common_reports_cf` with errors in the ordered original windows.
Raw offsets and signed error bounds appear in these witnesses; independently
shifting an error interval without changing its width need not alter a
worst-case width, but can change a section for observed values.

All `*_cf` scalars are `[negative, partialQuotients]`, where the continued
fraction terms are strings written in **binary**, not decimal. For example,
`[false,["10"]]` means 2; `[false,["0","11"]]` means 1/3. JSON numeric
inputs are interpreted as parsed binary64 values, then modeled exactly.
The independent-error wire admits up to 16 increments and 16 rows.
Larger inputs are rejected; an exact work-limit status contains no claimed
optimum. Some exact witness reports are non-dyadic; retyping a rounded
decimal as a real observation changes the constraints and is not a
round-trip check of that witness.

## 2. Condition on actual reports, without retraining

Use `condition-iv-finite-reference-fusion --input section.json --out section-result.json`
with schema `clotho.iv-finite-reference-section-query.v1`, the same registered
input nested as `design`, `delivered_reports_qualified: true`, and a subset
`reports: [{"id":"A","value_v":1},{"id":"B","value_v":1}]`. The attainable
target interval is [0,2] V in the example. Report order does not affect the
result; unknown or duplicate IDs are rejected. An empty list uses the
original prior. A contradictory packet is infeasible under the declared hard
model, not evidence that any specific instrument or report was wrong.

This wire takes a caller-supplied design and receipt qualification. It does
not attest clock order or that the caller froze the design before seeing the
outcomes. The worst-case design and a realized interval are different
answers; a worst-case witness report is not an observation.

## 3. Fair deadline comparison

`plan-iv-fused-reference-deadline` compares two optimized policies under the
same equal-unit budget, candidate roster and exogenous joint masks. `fused`
uses every selected timely read; `best_one` can request equally many but
uses only one in each mask. The minimax loss is the largest width over the
declared complete scenarios (at most 8 controls, 3 selected, 64 masks).
A no-arrival mask preserves the original width. Marginal arrival frequencies
cannot replace the joint masks.

For a fairer synthetic comparison, split the [1,3] cell at 2.5 s and add
C, the exact point at that new knot. When all requested reports are
guaranteed by the deadline, the independently optimized best-one
policy chooses C (width 3 V) whereas fusion chooses A+B (width 2 V),
even though each of A and B alone is worse than C. This is under the
same two-read budget and target, not a measured-device improvement.

Use schema `clotho.iv-fused-reference-deadline-query.v1` and the same
`design`, plus `knot_times_s`, `plan_at_s`, `prior_available_at_s`,
`deadline_s`, `qualified_common_clock`, `ordered_ties`,
`external_prior_not_future_measurement`, `exhaustive_exogenous_subset_stable`,
`concurrent_operators_qualified`, `equal_unit_budget`,
`delivery:[{id,event_at_s,receipt_window_s,may_drop}]`, and
`scenarios:[{id,arrived_ids}]`. Timestamps refer to one attested common
clock. Each candidate row can depend only on increments complete by its
declared event. The supplied pinned endpoint must be prior information, not
a future measured value. The masks are a modeling contract, not evidence
of what was delivered in an actual run.

## 4. When the independent finite model is wrong

- **One shared nuisance:** use `design-iv-shared-nuisance-fusion` for
  reports `B_j d+s_j η+ε_j` with one common, bounded η and separate residual
  intervals. Opposite sensitivities matter: `y_+=z+η` and
  `y_−=−z+η` identify z together without knowing η. Replacing η by an
  unrelated new error in each row destroys this information.
  Use `condition-iv-shared-nuisance-fusion` for realized values. The input schema is
  `clotho.iv-shared-nuisance-section-query.v1`; pass the original shared
  design, `delivered_reports_qualified`, and `reports:[{id,value_v}]`. It checks the complete
  reports, not just their difference. For q,η in [-1,1] and residuals
  ±1/16, both reports being 17/16 force q=0; both being 9/8 are infeasible
  despite the same report difference of zero. The realized section admits
  at most 14 original increments and 14 reported rows.
- **Continuous uniform integration:** use `design-iv-continuous-boxcar`
  when the target is the mean over a continuous interval and height between
  knots is unknown. For pins z(0)=0 and z(1)=1/2, slope bound 1, the sharp
  unconditioned mean width is 3/8, not zero as a straight line would imply.
  Two exact point cuts at 1/3 and 2/3 guarantee a worst width of 1/8.
  Set `endpoints_time_s:[[0,1],[1,1]]`, `endpoints_value_v:[[0,1],[1,2]]`,
  `max_rate_v_per_s:[1,1]`, and `exact_cut_times_s:[[1,3],[2,3]]` in
  schema `clotho.iv-continuous-boxcar-query.v1` with
  `assumptions_qualified:true`. Use either all fraction pairs `[numerator,
  positiveDenominator]` or all binary64 numbers, never a mixture.
  `condition-iv-continuous-boxcar` binds the design-result bytes by SHA-256
  and uses exact point reports, not a guessed knot or missing measurement.
  Finite sampled averages and arbitrary continuous instrument apertures
  are not interchangeable.
