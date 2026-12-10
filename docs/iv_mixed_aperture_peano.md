# C² forecast with intersecting mixtures of dwell averages and point reads

`clotho issue-iv-mixed-peano` forecasts a **future latent acquisition** from two already visible readings of the same current or voltage trace. Each acquisition can mix positive point samples and **continuous, uniform** dwell averages, including in the future target. Both past reads may cover the same physical times. This is an operator-level deterministic calculation, not a statistical prediction interval, a device model, an instrument qualification or a new-lot accuracy result.

From the repository root, using the native CLI on PATH:

```sh
clotho issue-iv-mixed-peano --input examples/mixed-aperture-c2/two-hidden-roots.json --out result.json
```

The output must not already exist. The example is synthetic; do not infer an SMU pulse response, instrument transfer function or hard curvature bound from it.

## Inputs and visibility

Use query schema `clotho.iv-mixed-peano-query.v1`. Each of the three chronological `windows` is an object with 1–32 `parts`. A point specifies `kind: "point"`, `at_s`, `weight`; a uniform specifies `kind: "boxcar"`, `start_s`, `end_s`, `weight`. Weights are positive finite component **masses**, not sample densities, and are normalized within each operator. A boxcar must have strictly positive duration. Repeated points and equivalent subdivisions of a uniform interval are allowed. Negative filter lobes, unknown kernels, and an arbitrary nonuniform response inside a dwell are not supported. Finite binary64 inputs are interpreted exactly as supplied; the protocol cannot restore unknown times, widths or decimal values lost upstream.

The clock, operator metadata and independent hard bounds must be qualified, available at issue, and use one time origin. Each past support must end by its own receipt, both receipts must be visible, and the first future support time must be **strictly after** issue. For other time equalities, the declared `ordered_ties` must authorize ordering. The three actual centroids must be strictly increasing. Clock and complete-window failures hold before read payload interpretation. There is no target reading field. The two errors are closed signed bounds on **reported minus latent** means; their Cartesian combinations must be allowed. Curvature cap M is in signal units per second squared.

## Why the result can be irrational

Let the three normalized measures be μ₁, μ₂, μ₃ with centroids c₁<c₂<c₃, and set a=(c₃−c₂)/(c₂−c₁), b=1+a. The signed functional L=μ₃−bμ₂+aμ₁ kills every affine trace. Twice integrating the second derivative gives

```text
L(f) = ∫ K(s) f″(s) ds,      K(s) = L[(t−s)₊].
A    = ∫ |K(s)| ds,          |f″(s)| ≤ M.
```

The second derivative of K consists of point masses plus constant densities between box edges. The native sweep propagates K, its slope and the density on all actual knots. On each normalized cell, K(u)=Au²+Bu+C (here A is the *local coefficient*, not the absolute area). The interior vertex is split first: endpoint signs alone cannot detect two interior roots. Constant, affine, no-sign-change and rational-root pieces have rational absolute area. For a simple irrational crossing with D=B²−4AC, P=∫K, and root z, the root equation gives P(z)=(−Dz−BC)/(6A). Each such crossing contributes a rational constant plus a **positive** coefficient D/(6A²) times √D, scaled by cell width. The emitted finite radical sum is exact without requiring canonical squarefree representation.

The two past means can always be matched by adding one affine function without changing curvature; c₁≠c₂ makes its two coefficients solvable. Thus the sharp lower and upper endpoints are the signed-error affine extremes minus/plus M times the exact absolute area. For continuous f″, opposite signs of K touching at an isolated zero make both true endpoints open when M>0; smoothing through shrinking neighborhoods approaches the bounds. An interval with K identically zero permits a continuous bridge, so isolated sign changes and separated sign runs must not be conflated. Zero cap always closes the endpoints.

## Output contract

An exact rational is serialized as `[negative,[binary_continued_fraction_terms...]]`. The term strings are base-2 integers, evaluated as an ordinary finite simple continued fraction with the outer sign.

* `abs_area_radical_cf` is **exact**: `rational_cf + Σ coefficient × sqrt(radicand)`, with `terms_cf` given as [coefficient, radicand]. `signed_area_cf` is diagnostic, **not** generally the halfwidth.
* Let [l,h]=`affine_bounds_cf` and M=`curvature_cap_cf`. The sharp endpoint pair is **[l−M·absolute_area, h+M·absolute_area]**; `sharp_endpoints_attained` marks actual membership in the C² class, not whether a displayed enclosing rational is attainable.
* `abs_area_bounds_cf` and the separate `lower_endpoint_bounds_cf`, `upper_endpoint_bounds_cf` are certified rational **lower/upper brackets for each true quantity**. `issued_exact` means both endpoint brackets collapse; `issued_certified_outer` means their rational edges are only enclosing values. The radical formula remains exact in both cases. HOLD returns no numerical certificate.
* Optional `refinement_steps` (default 12, integer 0–32) narrows rational brackets only; it never changes the algebraic answer. On each monotone interval containing a nonrational root, exact bisection isolates a strip. The rest is integrated analytically. Inside the strip, |∫K| is a lower bound and strip length × max endpoint |K| is an upper bound. More refinements cannot enlarge the certified interval; no floating root finder or grid-based sign decision is used.

## Reproducible control: endpoint sampling gives the wrong answer

The example's first operator mixes an atom at −1 and uniform [0,1] with masses 1:16, the second mixes atoms 0 and 2 with masses 9:16, and the future target is a point at 25/8. The mean coefficients are a=17/8 and b=25/8. All kernel knot values at −1,0,1,2,25/8 are nonnegative, yet K=s²−s+1/8 on [0,1] crosses at 1/2±√2/4. The signed area is 491/384; the **true absolute area** is 491/384+√2/12, and neither sharp endpoint can be attained for M=1. This implementation may emit the equivalent term (1/6)√(1/2). The core test evaluates the actual input operators on a different explicit continuous-curvature trace, without the kernel, obtaining 533/384: using signed area alone would exclude a possible trace.

For a point-only forecast or finite-atom design menu, see [intersecting finite acquisitions](iv_exact_overlapping_apertures.md). Do not replace a known continuous dwell with endpoint point samples to fit that interface.
