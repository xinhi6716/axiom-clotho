# Prospective fifth report with shared signed acquisition errors

    clotho predict-iv-fifth-c2-errors --input examples/fifth-c2/errors-before-fifth.json --out new.json

Four equal-spaced reports condition one future **reported** value, not a latent clean point and not an extracted switching event. The same signed error for a given prefix sample appears everywhere that sample is reused. No held report, guessed accuracy, training, external file or target fitting. Hardware and measured-device validation are not established.

**Example.** At unit spacing and unit curvature cap, use reports `[0,0,0,1]`, let only the fourth report have signed error in `[0,2]`, and make the fifth exact. The issued fifth range is **(−29/9, 29/9)**. If only the two error projections are permitted to vary independently, the same data and common path yield **(−11/3, 11/3)**. In particular 7/2 is admitted by the control, excluded by the shared-error model. These are deterministic feasible sets, not confidence or population-accuracy claims.

## Packet and output

Start with the [example](../examples/fifth-c2/errors-before-fifth.json) or the zero-error [point model](IV_FIFTH_C2_FORECAST.md). Input schema `clotho.iv-fifth-c2-errors-prefix.v1` replaces `zero_error_qualified` with `signed_error_box_qualified` and requires five ordered `report_error_bounds` entries. Each is `[[lo_n,lo_d],[hi_n,hi_d]]`, closed, in report units, for **reported minus latent**. Positive-only offsets, negative-only offsets, degenerate intervals and an asymmetric fifth bound are supported. Joint assumption: every combination in this five-box Cartesian product is allowed. It is not a globally shared drift, stochastic calibration, or evidence that actual errors obey the bounds. Bounds, cap, pole, common route/operator, point timing and target must be qualified before the trace; do not derive the fifth bound from its label. No rate, spacing, or aperture interval is silently substituted.

Registration, acquisition, receipt, issue and target checks are identical to the zero-error route; malformed and reversed bounds error and unsupported designs yield no certificate. The output is a new file; this command does not authenticate the declaration, freeze an external archive or score a held trace. A successful `conditional_fifth_report_forecast` contains:

* `lower_endpoint_cf`, `upper_endpoint_cf`: two separate [lower,upper] brackets, each for one sharp report endpoint. A bracket is an exact rational **enclosure**, not necessarily the exact endpoint. Binary continued fractions encode the magnitude alongside a sign flag. An inward enclosure edge must not be used for exclusion.
* `lower_dual_compact_cf`, `upper_dual_compact_cf`: isolating intervals for compact multipliers; the lower prediction uses the reflected packet. A rational optimum may collapse to one exact value. The formula below and these intervals specify the non-rational optima without rounding a grid extremum.
* `relaxed_lower_endpoint_cf`, `relaxed_upper_endpoint_cf`, and matching `relaxed_*_dual_compact_cf`: same meanings, after **only** the error-coordinate dependency is relaxed. Both models use one shared curvature function and identical hard error projections, pole, clocks and cap.
* `endpoints_attained`: false for positive curvature cap, true at cap zero, for both models. A collapsed endpoint bracket refers to the *numerical representation of one boundary*, not whether an observation can attain it. At zero curvature all endpoint brackets collapse and the dual fields are null.

## Why the report errors must be shared

The latent signal has the same fixed half-pole model as the [point route](IV_FIFTH_C2_FORECAST.md): one twice continuously differentiable path with `|z″| ≤ M` and an arbitrary affine-plus-half-pole fixture. Let `w=(-1/2, 2, -5/2, 1)`, `u=(0, 1/2, -2, 5/2)`, `P=w·Y`, `c=u·Y`, `s=Mh²`. If `e=Y−latent`, then for the same bounded continuous acceleration, the observed coordinate pair is
```
(P, next_report − c) = s * (∫K0 a, ∫K1 a) + Σ e_i (w_i, −u_i) + (0,e_4)
```
for prefix i=0,…,3. Knot heights of the two linear kernels are `(0,−1/2,1,0,0)` and `(0,0,−1/2,1,0)`. The pair therefore has closed support equal to the sum of the one-path moment set and five line segments. Dropping the shared error replaces the line-segment sum by its axis-aligned bounding rectangle; it does **not** replace the one-path set by a rectangle. Both comparisons use the prefix.

For `s>0`, the upper endpoint is c plus the minimum over finite λ of
```
s ∫ |K1+λK0| + Σ max_{e_i∈[lo_i,hi_i]} (λ w_i − u_i) e_i + hi_4 − λP .
```
The lower endpoint is c minus the upper residual at −P with all five signed intervals reflected. The first coordinate is possible exactly **strictly inside** `[min w·e − 7s/6, max w·e + 7s/6]`. Both extremes require a discontinuous maximizing acceleration for K0. Every interior P is possible. A finite supporting slope exists there; each support direction for the two-kernel path requires a sign change in the acceleration, so **neither report boundary is attainable for s>0**, even on an exposed error face. Smoothing the path and interpolating with feasible pairs on the opposite side of P corrects its first moment without changing the limit. Continuous paths and the error box are convex; all ordinates between the two bounds are attained.

The program integrates the point-path support and adds, for each report, the exact maximum of its signed linear coefficient over its declared box. At a zero coefficient the same error may traverse that segment; both subgradient ends are retained without pretending its two coordinates are independent. Known cone boundaries and error switches are tested before 16 compact-multiplier bisections. Lower bounds on each supremum come from chords of matched members of the **closed** moment-plus-segment set; upper bounds come from supporting lines. At compact λ=±1 (infinite unscaled multiplier) the maximal ordinate on the entire exposed vertical face is used, including the fifth error. Compact λ here means λ/(1+|λ|).

At `M=0`, the prefix equality is exactly `P=w·e`; both domain ends are attained. Start all nonvertical segments at minimum x, take maximal y on vertical ones, and allocate the remaining x to segments in descending dy/dx order. Exchanging mass from a smaller to a larger slope can only improve y, so this constructs the exact achieved upper prediction. Reflection constructs the lower. For `[0,0,0,1/2]` with only fourth error in `[0,2]` and exact target, the prefix fixes that error to 1/2, giving the singleton **{0}**; unlinked error projections would allow the entire **[−15/4, 5/4]**.

## Constructive shared-face check

With all five errors active, take the prefix and error bounds in the unit test `exact_face_with_all_five_nuisances_has_smooth_fixed_prefix_approximants`. The upper supporting slope λ=1/4 gives unconstrained error `e1=7/13` inside its interval and four signed extrema. The optimal acceleration changes from −1 to +1 at time 11/5. A continuous linear ramp across `[11/5−δ,11/5+δ]`, a change of `−δ²/6` to e1, and an explicit affine-plus-pole correction leave all four reported samples unchanged **exactly**. The resulting future is `−758/175−5δ²/12`: a sequence of genuine C² witnesses approaches, but cannot attain, the reported open endpoint. A second test independently enumerates all one-free-coordinate box-section vertices for zero curvature instead of using the solver's slope ordering.
