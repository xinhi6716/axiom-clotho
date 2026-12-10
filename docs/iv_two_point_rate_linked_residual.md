# A shared calibration and per-reading residuals on one rate/curvature-bounded trace

`clotho issue-iv-two-point-rate-linked-residual --input QUERY.json --out NEW.json`

Forecast the **latent** current or voltage at the target, not a new meter
reading. Each of the two delivered point reports obeys

```text
report_i - z_i = a_i + b_i*g + u_i .
```

One scalar `g` is shared and belongs to a prequalified closed band. Each
`u_i` has its own closed signed residual band: **every** combination in
the product of these three bands is permitted before coupling through the
trace. The residuals need not be zero-centered; independence here means
Cartesian, not statistical. This is not a correlated residual, an unknown
future reading error, or a window average. Both derivative bounds apply to
the **same** undisturbed C² trace from the early event to the target.
Use the [pure linked](iv_two_point_rate_linked.md) command if the residual
is exactly zero, and the [report-box](iv_two_point_rate_box.md) command
for a purely Cartesian error set.

## Try a case where calibration endpoints give a wrong forecast

```json
{
  "schema":"clotho.iv-two-point-rate-linked-residual-query.v1",
  "case_id":"signed-residual-demo","signal_unit":"A",
  "issue_at_s":0,"target_at_s":1,"rate_cap":1,"curvature_cap":1,
  "calibration":[-0.125,0.125],"bounds_available_at_s":-2,
  "independent_bounds_qualified":true,"qualified_clock":true,"ordered_ties":true,
  "points":[
    {"event_at_s":-1,"available_at_s":-1,"reading":0,
     "error_affine":[0,3],"residual":[-0.0625,0.0625]},
    {"event_at_s":0,"available_at_s":0,"reading":0,
     "error_affine":[0,1],"residual":[-0.0625,0.0625]}
  ]
}
```

The sharp support is **(−1,+1) A**, not the narrower ±127/128 A obtained
by testing only both calibration endpoints. The fixed-`g` upper and lower
limits are `1−2(g+1/16)²` and `−1+2(g−1/16)²`. The two limits optimize at
different interior calibrations (upper: −1/16; lower: +1/16).

For an explicit counterexample to corner enumeration, use the upper calibration
−1/16 and residuals (+1/16,−1/16). Both corrected past points equal 1/8.
Start with velocity `v(t)=t+1/2` on [−1,1/2], then 1 on [1/2,1].
Smooth the downward **acceleration** step: on
`[1/2−eps,1/2+eps]` let acceleration decrease linearly from 1 to 0,
keeping the rest unchanged. The new velocity joins the same constant 1,
and both hard bounds hold. The genuine C² endpoint is
`1−eps²/6 = 383/384 A` at eps=1/8, outside the corner-only forecast.
The number 1 itself is a supremum, not an attainable endpoint.

Two fair but different relaxations are wider: the closed common-prefix
derivative relaxation gives ±9/8 A; breaking the calibration tie into
independent marginal bands gives closed ±19/16 A **even with both bounds
on one trace**. None of these examples is measured semiconductor performance.

## Why the support is sharp

Write `h=t1−t0>0`, `tau=T−t1>0`, `C=Lh`, and let `[Ai(g),Bi(g)]`
be the two latent bands from the report-minus-error equations. A
calibration is feasible exactly when both `A1−B0≤C` and `A0−B1≤C`:
the speed strip intersects the rectangle, and an affine path realizes
every surviving pair. These linear tests clip `g` to one closed band.

For fixed `g`, let `U(D)` be the sharp upper future displacement at true
past contrast `D=z1−z0` with joint derivative caps. As in the
[point construction](iv_joint_rate_curvature.md), `U` is nondecreasing.
It is also concave: admissible traces and their contrasts and displacements
mix linearly. The largest recent level and the largest achievable contrast
are realized together:
```text
y = min(B1, B0+C),   d = min(C, y−A0) = min(C, B1−A0).
```
The upper profile is therefore `F(g)=y(g)+U(d(g))`. It is concave in
`g`: `y,d` are minima of affine lines and `U` is concave and nondecreasing.
At most two distinct interior seams produce at most three affine faces.
A singleton feasible calibration also gives one face.

On each face the pure linked [one-dimensional optimizer](iv_two_point_rate_linked.md)
finds the **entire** maximizing calibration band using rational arithmetic
alone, without evaluating the attained value. Glue those bands using
concavity: for a face [a,b] with local best [l,r], require `g≥l` if l>a
and `g≤r` if r<b. Otherwise leave that side unrestricted. Any global
maximizer satisfies every restriction: one outside [a,b] requires the
corresponding nearest endpoint of the face to be a local maximizer.
Conversely, a point in the intersection is best on its own face and
passes the restrictions from all others; if another point were higher,
the intervening increasing/decreasing side of a concave profile would
exclude it. This gives the full global band without ranking irrational
endpoints of losing cells.

Only now evaluate a globally winning prefix. Traverse all winning
faces for a C²-attaining contrast, not just the first calibration on a
flat maximum. For fixed recent level a smaller contrast cannot improve
topology: below speed saturation the maximum is strictly increasing;
at saturation a contrast strictly above the first saturation point
can attain the limit, and exactly at that first point none below can
attain it. Reflect all latent levels for the lower side. Convex mixing
of true admissible traces, calibrations and residuals fills the interior.

## Output and abstentions

- `support_cf` and `endpoints_attained`: true lower/upper limits and
  whether they belong. `width_cf` is the numerical span of these bounds.
- `feasible_calibration_cf` and `optimizing_calibration_bands_cf`: exact
  shared-calibration bands, lower then upper for the optimizing bands.
  Optimizing bands include **all limit optimizers**, not only attainable ones.
- `calibration_witnesses_cf`, `optimizing_prefixes_cf`: one calibration
  and an [early,recent] feasible past for each endpoint. The pair witnesses
  the endpoint when marked attained and otherwise witnesses only the limit.
- `common_calibration_relaxed_hull_cf` intersects separate closed speed
  and curvature inequalities **at the same g and latent prefix**, before
  projecting. This always encloses the forecast.
- `cartesian_hull_cf`, `cartesian_endpoints_attained`: recompute the
  sharp joint-derivative support after projecting each latent level
  over the **already speed-feasible g band** separately.
- `vertex_only_hull_cf`, `vertex_undercoverage`: negative control using
  only the two speed-feasible ends of `g`, not a valid general predictor.
  The flag tests numerical limits rather than endpoint inclusion.

Inputs mean their exact finite binary64 values; all arithmetic after
conversion is rational. Output is signed binary continued-fraction
transport. An irrational **main** limit gives `nonrational_exact_endpoint`;
an irrational optional control evaluation leaves only that control null.
Missing or unqualified bounds, unavailable reports, a missing residual
(`missing_point_residual`), or infeasible calibration yield no numeric
forecast. Invalid visible fields or a future label are rejected; a late
payload is not interpreted. No overwrite, hidden labels, verification of
measurement assumptions, or stochastic coverage.
