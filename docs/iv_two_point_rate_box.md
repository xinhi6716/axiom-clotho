# Forecast a latent point from two bounded-error reports

`clotho issue-iv-two-point-rate-box --input QUERY.json --out NEW.json`

The input is **two received point reports**, not two error-free samples. For
report `r_i`, its signed error is `e_i = r_i - z_i`; a closed error interval
`[e_min,e_max]` gives latent interval `[r_i-e_max, r_i-e_min]`. Both
intervals must be supplied, even if they are exactly zero. The joint allowed
errors must be the full Cartesian product. This is a hard-set assumption,
not a claim that two random variables are statistically independent. If a
shared offset or another link between errors is known, the box is an outer
relaxation, not sharp for that linked model.

## Run a synthetic example

```json
{
  "schema": "clotho.iv-two-point-rate-box-query.v1",
  "case_id": "boxed-synthetic",
  "signal_unit": "A",
  "issue_at_s": 0,
  "target_at_s": 1,
  "rate_cap": 1,
  "curvature_cap": 1,
  "bounds_available_at_s": -2,
  "independent_bounds_qualified": true,
  "qualified_clock": true,
  "ordered_ties": true,
  "points": [
    {"event_at_s": -1, "available_at_s": -0.5, "reading": 0, "error": [-0.125, 0.125]},
    {"event_at_s": 0, "available_at_s": 0, "reading": 0, "error": [-0.125, 0.125]}
  ]
}
```

The actual support is **`(-35/32, +35/32) A`** and both endpoints are open.
The same reports and bounds used in separate speed/curvature predictions
give the closed comparison interval `[-9/8,+9/8] A`. Width is `35/16` vs
`9/4`, a `1/36` reduction relative to the matched control. Treating the
two reported zeros as exact would incorrectly claim `(-7/8,+7/8)`.

Widen both boxes to ±1/4: the numerical bounds agree with the comparison
(`[-5/4,+5/4]`), but the joint prediction **excludes** both endpoints.
Widen to ±3/8: both endpoints are attainable. Thus width alone does not
identify all differences. An open upper endpoint at a threshold certifies the latent point is
strictly below it; a closed upper endpoint certifies only “at or below.”
Use exact values, not rounded displays, for that distinction.

The predicted quantity is the **latent signal value** at the target, not
a future noisy report. Units are A or V; rates are units/s and curvatures
units/s². A common, undisturbed C² trace and hard independent model/error
bounds must be qualified *before issue*. An aperture average, clipped ADC
code or command timestamp is not a true point read. No target measurement,
learned noise levels or held labels are inputs.

## Why two faces suffice, including for open endpoints

Set the earlier-to-recent time span to `h>0`, and the recent-to-target span
to `tau>0`. Shift the clock so recent time is zero. Write `[a0,b0]` and
`[a1,b1]` for the true earlier/recent value boxes, and `k=Lh`.
Only the part of the rectangle in `|z1-z0|<=k` is feasible. Conversely,
every such pair has an affine C² continuation satisfying both derivative
bounds, so an empty intersection is a genuine incompatible prefix, not
a missing target or ordinary failed prediction.

For fixed `z0,z1`, the supremum of future displacement is `U(D)`,
`D=z1-z0`, as in the [fixed-point rate/curvature derivation](iv_joint_rate_curvature.md).
It is nondecreasing in `D`. At fixed feasible recent value `x`, the
largest displacement comes from the least feasible earlier level; its
contrast is `min(k,x-a0)`, nondecreasing in `x`. The upper objective is
`x+U(min(k,x-a0))`; raising `x` strictly increases it. The lower
objective follows by reflecting the signal:

```text
recent lower, upper = max(a1,a0-k), min(b1,b0+k)
hold if lower > upper
maximizing pair: (max(a0,upper-k), upper)
minimizing pair: (min(b0,lower+k), lower)
```

For positive caps, the fixed-pair formula chooses the largest recent
velocity compatible with the past. Its best future displacement is strictly
increasing in past contrast before that velocity hits +L. On the remaining
plateau the endpoint is open exactly at the first contrast reaching +L,
then closed whenever there is strict past slack. Therefore a smaller
contrast on the same maximizing face cannot close an endpoint marked
open at its largest feasible contrast. A smaller recent level cannot tie.
Reflect for the lower side; zero-rate or zero-curvature cases are affine.
Convex mixing preserves both error boxes, all derivative bounds and C²;
all points strictly between the extremes are attainable. The two optimized
pasts are feasible pairs, but do not certify an extremal C² extension if
that future endpoint is open.

For an explicit near-extremizer in the ±1/8 example, take the upper
prefix `(-1/8,1/8)` and past velocity `3/4+t`. The ideal future reaches
speed one at time `1/4`, then stays there. For `0<eps<1/4`, keep the ideal
acceleration outside `[1/4-eps,1/4+eps]`; inside, decrease acceleration
linearly from one to zero. This C² path obeys both bounds, ends the transition
at speed one, and its future level is exactly `35/32-eps²/6`. The limit
itself would require a discontinuous acceleration. Reflection gives the
other side.

## Matching the independent controls

Use the very same reports, clocks, hard error bounds, rate bound `L`
and curvature bound `M`. For a fixed pair with contrast `D`, let
`s=tau/h` and `R=M*tau*(h+tau)/2`. The two **closed** relaxed future
upper-displacement bounds are `L*tau` and `s*D+R`. Lower bounds follow by
reflection. One comparison projects the individual controls and intersects
their hulls. A second first intersects them at one *common feasible prefix*
and only then projects: use the same faces above with
`U_relaxed(D)=min(L*tau, s*D+R)`.

These controls coincide in this two-point Cartesian setting. If the
raw curvature-maximizing corner is feasible, that corner maximizes the
upper endpoint of both relaxed controls. If it exceeds the positive
displacement strip, the speed-clipped maximizing face has `D=Lh`;
at that face the curvature allowance is at least `L*tau` and the speed
control binds. A curvature-maximizing corner below the negative strip
means the whole rectangle is infeasible. Reflection proves the lower case.
Both controls are computed separately in the implementation. They are
closed hulls; no statement is made that the speed-only envelope is attained
for every saturated past under smoothness. Do not double-count a gain
against these two equal controls.

## Result and abstentions

`support_cf` gives infimum and supremum, with inclusion from
`endpoints_attained`. `optimizing_prefixes_cf` gives [earlier,recent] for
the lower and upper sides. `strict_common_prefix_gain` compares widths;
`strict_common_prefix_set_gain` also counts excluding an endpoint of an
otherwise identical closed control. All `_cf` fields use the exact signed
continued-fraction representation `[negative,[binary quotient terms]]`.
Numerical inputs mean their exact finite binary64 values; time differences
and error-box subtraction are formed as rationals.

Unqualified clock or bounds, late/unknown receipt, a missing hard cap,
error interval or report, an infeasible rectangle, or any irrational
*optimizing* endpoint causes abstention without a numerical prediction.
Irrational, non-optimizing interior candidates do not force abstention.
Invalid visible intervals, non-finite coordinates and unknown fields are
errors. These are conditional deterministic support statements, not
experimental coverage or evidence for any semiconductor device.
