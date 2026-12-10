# Joint rate and curvature with one shared affine calibration

`clotho issue-iv-two-point-rate-linked --input QUERY.json --out NEW.json`

Use this command when two received point reports share **one** hard,
registered calibration parameter `g`. With `error_affine: [a,b]`, the
error is **report minus latent**, `e_i = a_i + b_i*g`. The range of
`g` is a closed interval. This is a one-parameter joint model, not an
independent box at each point, not a pair of independent offset and drift
quantities, and not a statement about random noise. No additional
unmodelled per-point residual is permitted by this interface.

The predicted quantity is the **latent** current or voltage at the
target, not a raw report under a future calibration. An independently
qualified speed (units/s) and curvature (units/s²) must bound one
undisturbed C² trace throughout the declared period. The same clock,
receipt/issue ordering, signal identity and held-bound rules as the
[Cartesian report-box command](iv_two_point_rate_box.md) apply. The target
value is never a query field.

## Example: checking only calibration corners undercovers

```json
{
  "schema": "clotho.iv-two-point-rate-linked-query.v1",
  "case_id": "shared-g-calibration",
  "signal_unit": "A",
  "issue_at_s": 0,
  "target_at_s": 1,
  "rate_cap": 1,
  "curvature_cap": 1,
  "calibration": [-0.125,0.125],
  "bounds_available_at_s": -2,
  "independent_bounds_qualified": true,
  "qualified_clock": true,
  "ordered_ties": true,
  "points": [
    {"event_at_s":-1,"available_at_s":-1,"reading":0,"error_affine":[0,3]},
    {"event_at_s": 0,"available_at_s": 0,"reading":0,"error_affine":[0,1]}
  ]
}
```

Here the recent latent reading is `-g` and latent contrast is `2g`.
The fixed-`g` supremum is `7/8 - 2*g²`; the corresponding infimum is
its negative. This gives **`(-7/8,+7/8) A`**, from the interior
calibration `g=0`. The two calibration endpoints both give only
`(-27/32,+27/32) A`. That is undercoverage, not a tighter valid forecast.
For example, the accelerations on the extremal upper path for `g=0`
can be smoothed across the rate kink to attain `7/8 - eps²/6`, greater
than `27/32` for sufficiently small positive `eps`.

The same-calibration independent derivative relaxation gives the closed
hull `[-1,+1]`. If the two calibration errors are instead replaced by
their Cartesian marginal bounds, their now-independent centers give
the different sharp support `(-9/8,+9/8)`. These are different
relaxations and neither substitutes for the stated linked model.

## Optimize the common parameter, and preserve topology

Let `h=t1-t0>0`, `tau=T-t1>0`, `L` be the speed cap, `M` the curvature
cap, and `D=z1-z0` the past latent contrast. Clip the supplied calibration
band by `|D| <= L*h`; this is necessary and sufficient because each
retained pair has an affine realization. The feasible set is one
closed interval, possibly a singleton.

For any fixed contrast the best displacement `U(D)` uses the
[exact rate/curvature construction](iv_joint_rate_curvature.md). Define
`G(p)=integral from 0 to h of max(-L,p-M*s) ds` and
`u(p)=integral from 0 to tau of min(L,p+M*s) ds`.
For `D<G(L)`, choose `p=G⁻¹(D)`; otherwise use `p=L`.

If the contrast varies with calibration, write the recent level as
`a+b*D`. For positive caps, when `b>0` the upper objective is
increasing in `D`; for `b=0` its global argmax is
`[G(L), L*h]`. If `b<0`, the positive-to-negative derivative on the
rising velocity regime is

```text
u'(p) + b*G'(p) = min(tau,(L-p)/M) + b*min(h,(p+L)/M).
```

It is nonincreasing and piecewise affine with at most two interior
breaks. Its complete zero set (an exact rational root or interval)
is mapped through `G` and clipped by the feasible contrast range.
Above `G(L)` the objective falls when `b<0`. Thus both
optimizer endpoints and all flat ties are found without a numerical
optimizer, inverse-root comparisons, or guessing an endpoint of the
calibration range. A constant contrast or a zero derivative cap is
handled by direct linear maximization. Negating the latent signal
gives the lower side.

For positive caps, a fixed-contrast endpoint is attainable either
with strict past slack `D>G(L)` at speed `L`, or by a continuous
full ramp on both spans with `M*h-L <= p <= L-M*tau`; exact first
or last boundary contact is allowed. Search the *entire* optimal
contrast interval for one of those witnesses, not just an arbitrary
tie. Otherwise the endpoint is open: a genuine C² path can converge
to it, but attaining it forces an acceleration jump. Sound interior
points follow by convex mixing: `g`, the affine error equations,
both derivative caps and the trace remain admissible under mixing.

## Read the issued file

- `support_cf` contains the infimum and supremum; use the matching
  `endpoints_attained` flags to decide inclusion.
- `optimizing_calibration_bands_cf` are the **complete** lower/upper
  optimizing bands of limit values. They are not the sets of
  calibrations permitting the endpoints to be attained.
  `calibration_witnesses_cf` gives an attaining optimizer if one exists,
  else a limiting optimizer.
- `common_calibration_relaxed_hull_cf` uses the same feasible
  calibration for both closed independent constraints. It maximizes
  the minimum of the two affine upper bounds (and mirrors the lower
  calculation), checking the seam as well as both feasible endpoints.
- `vertex_only_hull_cf` is a *negative-control diagnostic*: for each
  direction it evaluates only the two **feasible** calibration endpoints.
  `vertex_undercoverage` compares numeric bounds only. These diagnostics
  can be null if a vertex requires an irrational value, even when
  the main forecast can be issued exactly.
- Exact fields use signed binary continued fractions
  `[negative,[binary quotient terms]]`; the input meaning is the exact
  finite binary64 rational. A genuinely irrational optimal support
  endpoint produces `nonrational_exact_endpoint` with no numeric forecast.

Missing, unqualified, late or incompatible information also abstains.
Invalid visible inputs and unknown fields fail with no output file.
These guarantees are conditional on the declared deterministic model.
The example is synthetic, with no chip validation or calibration coverage.
