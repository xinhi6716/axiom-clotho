# Three received points: predict a future current or voltage

`clotho issue-iv-three-point-curvature --input QUERY.json --out NEW.json`

Three past **point values** can distinguish “strictly positive” from “possibly
zero” even when adding the third observation changes neither the printed
endpoint values nor the width. This command returns the infimum, supremum,
and whether each is attained. It also evaluates a fair control: all three
two-point forecasts use the same three-input record, hard cap, issue time,
and future target; their closed intervals are intersected.

## Run the smallest distinguishing example

```json
{
  "schema": "clotho.iv-three-point-curvature-query.v1",
  "case_id": "three-equal-points",
  "signal_unit": "A",
  "issue_at_s": 0.25,
  "target_at_s": 1,
  "curvature_cap": 1,
  "bounds_available_at_s": -3,
  "independent_bounds_qualified": true,
  "qualified_clock": true,
  "ordered_ties": false,
  "exact_points_qualified": true,
  "points": [
    {"event_at_s": -2, "available_at_s": -1.75, "reading": 1},
    {"event_at_s": -1, "available_at_s": -0.75, "reading": 1},
    {"event_at_s": 0, "available_at_s": 0.125, "reading": 1}
  ]
}
```

With these synthetic data, the recent pair allows the **closed** interval
[0, 2] A. Intersecting all three separately evaluated pairwise intervals
still gives [0, 2] A. Requiring one twice continuously differentiable path
through all three points gives **(0, 2) A**: `endpoints_attained=[false,false]`,
`zero_in_support=false`, `strict_width_gain_vs_all_pairs=false`,
`strict_set_gain_vs_all_pairs=true`. The future point must be positive, but
there is **no uniform positive margin**. At the same times and cap, readings
[-0.75, 0, 0] instead give **[-1, 0.75) A** versus the closed pairwise
control [-1, 1] A: this time the width also falls, from 2 to 1.75 A.

## What qualifies

- `points` must be the actual **latent instantaneous** current (A) or
  voltage (V) of one undisturbed trace, in strictly increasing event-time
  order. Each must be complete and available by issue. A boxcar average,
  interval integral, noisy report with unreported error, digitizer code or
  sample-center timestamp alone is not an exact point.
- `curvature_cap=M` is an independently qualified, finite, hard upper
  bound on |z″| in A/s² or V/s² on the **whole first-event-to-target
  interval** of this same C² trace. The three inputs do not identify it.
  A rate cap, nominal ramp setting or fit to the three readings is not a
  substitute.
- A registered common clock distinguishes an event from receipt of that
  event. Numeric event ≤ own receipt ≤ issue and bounds receipt ≤ issue are
  required; equality in any of those orders requires `ordered_ties=true`
  backed by an independent ordering record. Issue **must** precede target.
  Delivery of an older event may be delayed past receipt of a newer event
  as long as all are available by issue. An unknown receipt is not on time.
- The target is a **future latent point**, not a future raw instrument
  report. A change of path, read disturbance, channel reference, aperture,
  mechanism or clock is not automatically covered by a shared field name.
  No held target or score may be supplied to the issuer. These flags
  declare independent evidence; the code does not verify the hardware.

## Why the result is sharp

Write a=t₁−t₀, b=t₂−t₁ and τ=t₃−t₂, all positive. Let P=x₂+τ(x₂−x₁)/b
and S=(x₂−x₁)/b−(x₁−x₀)/a. For M>0, C=S/M is the integral of g=z″/M
against the triangle increasing linearly from 0 to 1 over the first
interval and decreasing from 1 to 0 over the second. Thus |C|≤(a+b)/2.
This condition is sufficient: constant curvature 2S/(a+b), with an affine
correction, interpolates the three readings.

The future residual (z(t₃)−P)/M integrates the same g against a different
weight: zero on the first interval, τ(s−t₁)/b on the second, and t₃−s on
the future interval. Let L=τ(b+τ)/2 and C*=(b−a)/2. For the upper end:

| Past contrast | Supremum | Attained by a C² path? |
| --- | --- | --- |
| C>C* | P+ML | Yes: vary the first-interval curvature continuously, keeping +M at its right end and beyond. |
| C=C* | P+ML | No: attaining it forces −M immediately to the left of t₁ and +M to the right. |
| C<C* | P+M(L−τb u²), u=1−√(1−(C*−C)/b) | No: a switch is forced at t₁+bu, including u=1 at t₂. |

The earliest negative curvature costs nothing for the future objective.
On the second interval the cost per past-moment change is
τ(s−t₁)/(t₂−s), strictly increasing, so the extremizing relaxed
curvature switches once from −M to +M. Continuous ramps approach its
objective. For non-extreme C, mix a smoothed ramp with a small amount of
constant curvature of the correcting sign to restore the *exact* past
moment; the required mixing tends to zero. An affine correction restores
the three levels. For the extreme negative contrast keep all past
curvature at −M and smooth the reversal only after t₂. Reflection of all
three inputs gives the lower endpoint and its attainment flag. Convex
combinations of admissible paths realize every intervening value. If M=0,
only collinear inputs are compatible, with a unique affine target.

For a separate two-point control with past spacing h and horizon d from its
latest time, the center is its secant extrapolation and the attainable
radius is Md(h+d)/2. For a compatible triple, the oldest-pair center
differs from the latest-pair center by (b+τ)|S| in absolute value, and its
radius is larger by M(b+τ)(a+b)/2. The outer-pair center differs by at
most τa|S|/(a+b) and its extra radius is Mτa/2. Hence both contain the
latest-pair interval. Each pair is evaluated explicitly; their intersection
is not a proof that a single path can attain the same endpoint for all
pairs. That is exactly the information the three-point forecast adds.

## Output and abstention

`support_cf`, `latest_pair_hull_cf` and `all_pairs_intersection_cf` use
lower/upper order. Exact scalars use `[negative,[binary CF terms]]`: for
example `[false,["0","100"]]` is 1/4. Decimal inputs refer to their parsed
finite binary64 values; subsequent clock differences, comparisons, square
roots (when exact) and support calculations are rational, not float
tolerances. Nonzero-to-zero underflow in a visible number is rejected.

A feasible triplet with a required nonsquare rational radicand produces
`nonrational_exact_endpoint` and **no issued interval or partial endpoint**.
This version deliberately does not counterfeit an exact irrational using
decimal bounds. Incompatible past readings produce `incompatible_exact_points`.
Missing inputs/bounds, unavailable receipts and unqualified clocks, bounds
or exact points produce a named abstention with null forecast fields.
Opaque numeric payloads do not affect a failed qualification/clock gate.
Malformed clock metadata, unknown fields and invalid visible inputs are
rejected. The output file must be new. These are deterministic conditional
supports, not statistical prediction intervals or evidence of success on a
device, held wafer, process lot or RRAM mechanism.

For exact irrational endpoints and native held-band comparison, use the
separate [algebraic issue and score commands](iv_three_point_curvature_algebraic.md).
