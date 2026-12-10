# Four uncertain past points, one pre-target fifth-point forecast

`clotho predict-iv-boxed-affine-fifth --query examples/iv_boxed_affine_fifth.json --out new.json`

**Question.** Given four equally spaced point reports, what *entire interval* can the next report occupy under a single decaying mode plus an unrestricted affine drift? A different signed hard error may apply to every point, including the unknown fifth. A fifth reading is not an input. The old single-box externally sealed workflow in [IV_SEALED_AFFINE_FIFTH.md](IV_SEALED_AFFINE_FIFTH.md) retains its original command and contract.

## Admission and wire
The example is a complete v1 request. A rational is `[signed_i64_numerator,positive_i64_denominator]`; give four reports, an independently prebound closed pole band strictly inside (0,1), and five ordered error bands. Error is **reported minus true**. A prefix report y with error [l,h] implies truth in [y−h,y−l]. The fifth error is instead **added** at the end. The sharp reported support describes the model with a Cartesian joint hard-error set, not an empirical confidence interval; arbitrary dependence restricting that product could make it conservative. Never substitute five marginal confidence intervals for a joint hard bound.

Use one device, registered trial, route, unit (A or V), preparation, and instantaneous point operator throughout. `same_clock_qualified` attests that the supplied integer ticks are known on one clock; `independent_bounds_qualified` attests independent pre-registration of the model/rate and simultaneous signed-error contract. Registration must precede the first sample. All four samples and the target must lie on one positive-step grid; each prefix report must be received no earlier than its point and strictly before issue. Issue must be strictly before the target. Receipt order among prefix reports need not equal physical sample order. Nonpoint operators, an irregular grid, missing numerical inputs or unqualified chronology produce HOLD, not a forecast. Invalid/schema-injected inputs produce an error and no replacement file. An admissible but impossible prefix gives `prefix_incompatible`: there is no fifth interval. The copied query and exact endpoint witnesses permit deterministic replay; input times are attestations, **not** authenticated timestamps. This endpoint neither sees nor scores a held label and does not establish out-of-sample performance.

## Exact forecast
Write x_i = a + b i + c r^i with unrestricted real a,b,c. At any fixed 0<r<1, the three basis sequences are independent. Hence four prefix truths x are realizable iff

    w(r) · x = 0,     w(r) = (−r, 1+2r, −2−r, 1).

The next true value is F = 2x3−x2 + r(x3−2x2+x1). At fixed r a linear objective has an extremum on a vertex of the box/hyperplane slice. Such a vertex has at least three coordinates pinned; degenerate boxes are allowed. Enumerate 4 free coordinates × 8 choices of the other endpoints. Solving for the free coordinate gives a ratio of affine functions in r whose denominator never changes sign. Clipping it to its box requires only two affine inequalities in r. On that interval the free coordinate is monotone or constant. The derivative of F along each such clipped face has a fixed sign:

| Free coordinate | Derivative of F |
|---|---|
| x0 | x1−2x2+x3 |
| x1 | 2r(1+r)(x0−3x2+2x3)/(1+2r)^2 |
| x2 | (r²+4r+1)(2x0−3x1+x3)/(2+r)^2 |
| x3 | 2(1+r)(x0−2x1+x2) |

Thus only both ends of each surviving interval are needed, even when a past band straddles zero. The rate projection itself is an interval: because the coefficient signs of w are fixed, min_box w·x ≤ 0 ≤ max_box w·x imposes two affine inequalities on r. The full feasible set is compact, each nonempty fixed-r slice is convex, and its rate projection is connected. It is connected: a separation into disjoint compact sets would project to disjoint compact rate sets (each fiber is connected), contradicting the interval projection. Its continuous fifth-value image is therefore a **closed interval without holes**, with feasible common rate/prefix witnesses at both ends. Adding the independent fifth error preserves closed interval attainment. No floating-point conversion, division by a second difference, fitted fifth label, derivative of a measured waveform, or grid search is used.

## Fair comparison and replay
Output exact rationals as `[negative, [binary_simple_continued_fraction_terms...]]`. `rate_band_cf` and `past_bands_cf` are the sharper feasible projections, not copies of the input margins. `true_band_cf` and `reported_band_cf` are the joint fifth supports, with two witnesses using common rates and histories. `independent_reported_band_cf` uses the **same tightened** rate and all tightened past margins, and still uses a single rate across the whole F expression. It only discards dependence *between* that rate and the past coordinates and among the coordinates. Its extrema need not be attainable.

The synthetic example implies past boxes [3,4], [0,1], [2,4], [−1,4]. The prior [1/4,3/4] contracts to [1/4,1/3]. The exact future is [91/16,19/3]; at its endpoints the underlying past is respectively (3,1,2,15/4) at r=1/4 and (3,1,2,4) at r=1/3. The tightened marginal comparison gives [263/48,19/3]. Exact width 31/48 versus 41/48: removing infeasible combinations narrows this *one synthetic example* by 10/41. It is not an accuracy or experimental coverage result, does not identify an intrinsic mode or physical mechanism, and does not apply unchanged to integrated apertures, unregistered drift, multiple poles or physical device changes.
