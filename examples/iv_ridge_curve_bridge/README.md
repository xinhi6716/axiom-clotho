# From fitted Ridge to an exact, prospectively issued family

Run `python3 examples/iv_ridge_curve_bridge/replay.py /path/to/clotho`. This
fits a real native model on two **synthetic** owners, lifts an unobserved
four-knot query, issues a joint family and scores four synthetic zero currents.
The demonstration uses Python's standard-library fractions only as an independent
oracle; all four production commands are native. It checks twelve fitted
coefficients, every projected knot, the witness center and the sharp joint
radius. The currents were deliberately scaled by 2⁻¹⁵⁰, so a fitted reduced
coefficient denominator needs more than 128 bits. No parameters are manually
copied or rounded from the lift.

```text
fit-iv-complete-grid-ridge --input TRAIN --out MODEL
lift-iv-complete-grid-affine-plane --artifact MODEL --input QUERY --out LIFT
issue-iv-ridge-curve-plane --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --out ISSUE
score-iv-ridge-curve-plane --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --input HELD --out SCORE
```

* `PLAN` pins raw SHA-256 of MODEL, QUERY, LIFT and separate CERT. A digest
  alone is insufficient: the supplied lift must equal the canonical byte
  replay of the actual model and pre-sweep query. SCORE also reconstructs the
  entire issued family and compares canonical ISSUE bytes before reading HELD.
  Reformatting a frozen packet may invalidate an existing binding even if no JSON
  value changed. Output files are create-new.
* The model's signed, ordered acquisition grid, route, fixture, ordered feature
  names, target current in A, held owner and clock are checked. Model data do
  not themselves declare feature units: the plan and the independent certificate
  must agree on the ordered units. Gain is dimensionless; zero is in the
  **corrected feature's unit** (V here), not an additive current correction.
  Per-knot normalizers are strictly positive A and one radius is dimensionless.
  Supports and held currents accept integer numerator/positive denominator pairs.
  Fitted coefficients and scoring outputs use signed canonical continued fractions
  with **binary** quotients; the decoder rejects noncanonical or over-budget
  input rather than converting to floating point (budget: 4,096 terms / 8,192
  quotient bits per coefficient). The lift's display brackets never enter scoring.
* CERT covers this protocol, fixture, complete grid and feature map. The independent
  gain/feature-zero support is a **closed convex hull**, confined exactly to
  the replayed gain/zero rectangle; its owners must not appear on the model's
  protected held roster. Neither the certificate's origin, actual metrological
  validity nor independence from model training is proved by these checks.
  They are prerequisites, not something to learn from the hidden outcomes.
  An absent/rejected lift qualification cannot be promoted by CERT. Missing
  path/support qualification or a late/expired clock yields HOLD, not
  coverage; on an issuance HOLD the scoring command does not open HELD.
* Every knot shares the same `(g,z)` and uses `x′ = g x + z` for the named
  reference only. With one scalar reference at fixed x the curve depends on
  the effective corrected value, so even an exact fit does **not** identify
  separate physical gain and zero. The returned projections can all contain
  their separate readings while the full vector has no joint witness. The
  small fixture is for software verification, not calibrated device accuracy.

Templates contain null digest placeholders by design. The replay script binds
the actual bytes; editing placeholders by hand does not exercise the same check.

### Decide a window drop before observing the curve

`python3 examples/iv_ridge_curve_bridge/window_drop.py /path/to/clotho` runs
the native fit, lift, issue and `predict-iv-ridge-window-drop` commands.
It needs no held currents. The verified CF model, owner and query, certified
gain/zero hull, radius, scales and signed knot order are the ones used by
`score-iv-ridge-curve-plane`. No row or coefficient needs to be re-entered.

```text
predict-iv-ridge-window-drop --artifact MODEL --query LIFT_QUERY --lift LIFT \
  --qualification CERT --plan PLAN --issue ISSUE --input ACTION --out NEW
```

Freeze the ordinary [window-drop contract](../../docs/iv_window_drop.md) as
`PLAN.window_drop_contract`. In addition to qualifying the gain/zero transfer,
`CERT.hard_residual_box` must bind the raw `model_sha256`, the same ordered
`scales_a` and `radius` fractions as the plan, and
`independently_qualified_hard_joint_box: true`. The enclosing certificate
binds the grid, units, route, owner roster, support and validity clock. This
additional declaration is about feasibility of the **whole product of residual
intervals**, not marginal coverage. A missing/false declaration produces HOLD
even when the plan/action say true. A different model, ordered scales or radius
is an incompatible certificate (error). Neither independent calibration nor
the authenticity of timing/attainability declarations is established by SHA-256.

The synthetic fixture has a tiny positive difference `d` between adjacent
centers and residuals in ±½ A. The maximum possible drop is exactly `1+d` A.
Rounding this upper bound to binary64 gives 1 A and falsely rules out a drop
strictly greater than 1 A. The exact command returns `abstain`; some feasible
curves cross and others do not. This illustrates a representation error, not a
claim about resolvable physical current or switching in a real device.
