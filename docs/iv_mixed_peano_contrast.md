# Predict the signed contrast of two future mixed acquisitions on one trace

`issue-iv-mixed-peano-contrast` predicts the future latent difference **B−A**, not two independently synthesized trajectories. It uses the same two past reports, signed errors, hard curvature cap and original acquisition operators as a matched comparator. Each operator can independently mix weighted point samples and positive uniform continuous dwell averages. Neither future result is an input.

```sh
clotho issue-iv-mixed-peano-contrast \
  --input examples/mixed-aperture-contrast/shared-shape.json --out NEW.json
```

Use the [single-target mixed issuer's field definitions](iv_mixed_aperture_peano.md) with schema `clotho.iv-mixed-peano-contrast-query.v1` and **four** windows: past 0, past 1, future A, future B. The first two centroids must increase; the future centroids can increase, decrease or be equal. The target order defines the sign of the requested difference. The two past operators may overlap, and so may the two future operators. Every part of each actual past operator must be complete at its own receipt and visible at issue; every part of both future operators must begin strictly after issue. Use the declared qualification flags only for complete registered operators and **one common undisturbed C² signal in the given unit**. If an acquisition changes the trace or the two targets correspond to distinct interventions, this method does not apply. Error bounds are closed for reported minus latent; every Cartesian combination of the two past errors must be allowed. Qualification and window checks precede typed read/error parsing.

## Exact joint band and a certified gain

Write c₀,c₁,cₐ,cᵦ for the centroids, h=c₁−c₀>0, a=(cₐ−c₁)/h, b=(cᵦ−c₁)/h, and g=b−a. The affine contribution is g times the difference of the two past latent means. The residual functional has signed operator coefficients `[g,−g,−1,1]` and annihilates constant and linear traces. The same exact piecewise-quadratic Peano sweep as the single-target command integrates the absolute kernel. Its exact radius is M·∫|Kᵦ−Kₐ|, for hard curvature cap M. An affine adjustment fits both actual past means for any feasible continuous curvature. The signed past error pair is optimized only once, including when g<0. Sharp endpoints are open if a required sign switch would force a jump in continuous curvature, and closed if all opposite sign runs are separated by nonzero-length zero intervals (or M=0).

The matched reference subtracts the two **individually sharp** marginals, so its curvature radius is M·(∫|Kₐ|+∫|Kᵦ|). The opposite marginal extrema need not have a common trajectory or common read errors. The full-width cost of splitting the past errors is exactly

```text
error gain = 2 min(a,b) (e0_width+e1_width) + 2 e1_width .
```

The comparison cannot be defeated by overlapping rational rounding. Let L be the latest time in either past support, R the earliest time in either future support, and c=min(cₐ,cᵦ). Since L<R, both marginal kernels are exactly cₐ−s and cᵦ−s on (L,R). Their positive overlap certifies a rational **full-width curvature gain floor**:

```text
2M ∫ (|Kₐ|+|Kᵦ|−|Kᵦ−Kₐ|) ≥ 4M (R−L) (c−(L+R)/2).
```

In particular, this is a strict improvement whenever M>0 or either error band has nonzero width. With M=0 and exact reads the widths tie. The full exact gain is emitted too; subtraction can give negative coefficients on individual radicals while the overall gain stays nonnegative.

## Reading the result

* `contrast` is the single-trace B−A support; `independent_difference` is the matched, independently realized marginal subtraction. In either band, `radius_radical_cf` is the exact radius as rational + Σ coefficient·√radicand. Subtract it from the lower `affine_bounds_cf` value and add it to the upper.
* The separate lower/upper endpoint bounds are closed rational enclosures on each **true endpoint**. The `sharp_endpoints_attained` flags refer to the true set, never to the displayed bounding edges. `issued_exact` means both reported bands have exact rational endpoints; in `issued_certified_outer` at least one uses rational enclosures of exact algebraic endpoints. Neither status is a statistical confidence level.
* `total_width_gain_radical_cf` stores the exact difference of full widths, while `total_width_gain_bounds_cf` also incorporates the certified positive overlap floor and shared-error gain. `refinement_steps` (0–32, default 12) changes only rational brackets, not the radical expression or attainment. Rationals use the existing signed binary continued-fraction format. HOLD has no numerical forecast.

## Two synthetic source controls

The reports are zero at −1 and 0, M=1, error widths zero, issue at 1/4. In `shared-shape.json`, future A is a finite mixture with masses 1:10:1 at times 1,2,3; future B is half uniform [1,3], half point at 2. Both have center 2 **and variance 1/6**. Their matched independent radius is 37/6, closed. The contrast signed area vanishes, but its exact radius is **2/81**, open: on each half, in distance u from its outside edge, the kernel is u²/8−u/12 and changes sign at u=2/3. The full width is 99.5996% smaller than the independent comparator. A direct C² replay on the original measurement operators gives 109/4608, falsifying the zero-width answer that would follow from only matching the moments or taking the signed area.

In `irrational-shape.json`, replace A by atoms at 1/2,2,7/2 with masses 1:14:1. Its center stays equal to B's. On s∈[1,2], with u=s−1, the contrast kernel becomes u²/8−u/16−1/32, with interior root u=(1+√5)/4 and a symmetric root on [2,3]. The first/last half-second tails are negative triangles. The signed area is −11/192; the exact radius is **1/96+5√5/192**, open, versus the independent closed radius 1195/192. A valid C² trace, evaluated directly at the original points and by integration of its cubic over the dwell, gives 839/12288 > |−11/192|. These demonstrations establish conditional set geometry and test arithmetic; they do not estimate an instrument's aperture, establish noise bounds, or report physical-device performance.
