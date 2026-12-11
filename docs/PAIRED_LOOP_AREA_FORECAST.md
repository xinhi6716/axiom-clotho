# A signed area forecast for two matched, complete I–V sweeps

This command predicts **one observable** before the second sweep has finished: the signed trapezoidal integral of its reported current minus the first sweep's reported current, on the same ordered, closed bipolar voltage grid. It also returns sharp marginal intervals for each pending paired current. In general those marginal endpoints cannot all occur together. It does not reconstruct either absolute current curve.

```sh
clotho predict-iv-paired-loop-area --input examples/paired-loop-area/synthetic-query.json --out issued.json
```

## Use the right clock and scale

Both sweeps must belong to the **same physical device**, have distinct history IDs, and share the same fixture, electrical plane, voltage knots, acquisition order, current polarity/units and qualified clock. The authenticated owner/fixture and clock evidence are external: IDs, a Boolean and a query digest do not prove provenance. Never pool sweeps from different devices or independent fixtures. No private or measured device data are included.

Register the full voltage grid, a dimensionless per-knot contrast template, amplitude and drift hard bands, signed error boxes, paired protocol and future timing model independently of the target. Supply the first sweep's attained times and the received second-sweep prefix times/differences. The remaining second-sweep ticks form a **conditional registered schedule**, not claimed achieved times. Their clock can translate by one unknown common continuous shift in the supplied interval, preserving all within-suffix spacings. If a later observed report is at a different voltage, a different time shape, on a new fixture, across a reset or off the registered route, this forecast does not apply. It does not qualify interpolation across missing samples, select a template with target data, or learn a history model.

For the ordered knots define the reported difference (second minus first):

    D_i = a s_i + b (t2_i − t1_i + 1[pending i] δ) + e_i .

Here a is one signed amplitude for both histories, s_i is the preregistered signal template, b is **one common fixture-drift slope**, and e_i lies in its own closed signed report-minus-model band. A common fixture intercept cancels on differencing. An independent intercept change or drift reset between histories is outside this model. Error boxes allow every Cartesian combination; they are neither Gaussian errors nor a confidence interval. An envelope for a learned model can be used only if its simultaneous hard-box interpretation is independently justified. When error or timing is unbounded, leave qualification false rather than inventing a bound.

## Packet and time boundary

The [synthetic query](../examples/paired-loop-area/synthetic-query.json) is complete. Schema: `clotho.iv-paired-loop-area-query.v1`; no extra keys, options or target labels. Quantities are exact integer fractions `[numerator_i64,positive_denominator_i64]`; hard intervals are two ordered fractions. Voltages are in V; `current_unit` is A by default or explicitly A/mA/uA/nA/pA. Every current, error, amplitude and per-tick slope uses that one current unit. `future_shift_ticks:[lo,hi]` defaults to `[0,0]`; endpoints and clock fields are signed integer ticks. Computations are rational, including the difference of two clocks outside the i64 difference range.

- `qualified:true` asserts the matched owner, grid, protocol, calibration, model, time and joint hard-error qualifications above; false/missing suppresses predictions.
- `knots` holds 5–128 ordered pairs. Both time sequences strictly increase; the last first-history acquisition precedes the first second-history one. Positive and negative voltage excursions and equal initial/final voltage are required. An intermediate voltage may repeat; never sort rows by voltage. The ordered grid itself defines the quadrature, with both endpoints retained even at the same voltage.
- Registration is strict before acquisition/issue and the first history is complete before issue. `prefix` is contiguous from knot 0, has 0–32 reports, and leaves at least one pending knot. For every prefix knot `second_tick <= received_tick < issue_tick`; the earliest allowed pending acquisition is **strictly** after issue. Missing clocks, ineligible receipt/tie, unqualified scope or an open/unipolar route produce a HOLD. An empty amplitude–drift polygon is instead `incompatible_prefix`.
- Inputs are capped at 1 MiB. Schema errors, invalid fractions and reversed boxes are errors; output is atomically created without overwriting existing files. Input-byte SHA-256 is for reproducible provenance, not proof of an issue date.

## Why the range is exact

The sample functional is `Q = Σ_i (V[i+1]−V[i]) (D[i]+D[i+1])/2 = Σ_i w_i D_i`. It is a **signed** sampled current–voltage area (current × V), not dissipated energy, unsigned lobe area or the integral of an unknown continuous curve. Weights depend only on the frozen voltage grid. The observable is not a proof of intrinsic memory, a mechanism or state count.

1. Each attained difference and signed error band cuts the prior rectangle in `(a,b)` by a pair of closed half-planes. Clip with exact rationals, retaining segments and singleton points. The same feasible parameters must explain every prefix knot. No held suffix current is supplied.
2. Use the *reported* prefix values exactly once in Q. For a pending weight choose the appropriate side of its own signed error band. For fixed δ, Q is affine on the feasible polygon; for fixed polygon vertex it is affine in δ. Therefore stationary interior searches, independent pointwise envelopes, and δ grids are unnecessary: the two shift endpoints × polygon vertices attain the extrema. The continuous product domain is connected, so the projection is the entire closed interval.
3. `report_area_cf` is the issued range for the actual full reported difference. `clean_area_cf` is the **different** model-only contrast `a Σw_i s_i`, excluding fixture and report errors. Each of the two observable endpoints includes one simultaneous amplitude, one drift slope, one future shift, the entire ordered curve, every signed error, and the replayed area. Prefix entries must exactly reproduce their input; the implementation independently checks every box and endpoint dot product.
4. `independent_clock_area_cf` isolates the cost of breaking clock coherence. It retains one amplitude, one shared shift and all the same prefix constraints, but gives each pending knot its own prefix-compatible slope at that amplitude. At fixed amplitude each compatible slope interval follows by solving the prefix strips. Its lower and upper envelopes are piecewise affine with breakpoints at polygon-vertex amplitudes. All shifted separations are positive, so the signed weights choose the appropriate lower or upper slope without ambiguity. It suffices to evaluate those breakpoints and both common-shift endpoints. `independent_knots_area_cf` further replaces the pending curve by the product of **its actual sharp marginal intervals**, forgetting parameter and shift coupling across knots.
5. Each `*_cf` scalar is `[negative, [binary_partial_quotients...]]` for its unsigned continued fraction. There are no float-rounded equality or boundary decisions.

## Three synthetic falsifiers

With the included nine-knot loop and the two prefix reports of 50 µA, the signed observable is **[−2, 0] µA·V**. Combining its correct per-knot marginals as if independent would give **[−4, +2]**: even the positive sign can be spurious. The independent-clock comparator equals the sharp result here because the prefix pins the slope for each amplitude. With the same data but a future epoch shift in [0,2] ticks, the sharp reported area widens to **[−46/5, 0]**, while the clean model-only range stays [−2,0].

The test suite also holds amplitude at 2, removes the prefix, assigns slope [−1,2] µA/tick, and allows a shared future translation [−1,2] ticks. All matched epoch separations are identical before the common shift. The real shared affine component cancels exactly around the closed loop: **−2 µA·V**. Rechoosing the slope for each knot instead gives **[−200, +196] µA·V**. This is synthetic conditional accounting, not a measured-width or forecasting-accuracy gain.
