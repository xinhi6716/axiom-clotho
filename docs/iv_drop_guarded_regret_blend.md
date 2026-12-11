# Protect one operating decision in a continuous minimax-regret blend

Two fixed arms can have an excellent whole-curve blend that reverses an independently known operating decision. This prospective command asks: **among all blends that preserve the same registered signed drop/no-drop decision as every admissible truth curve, which has the smallest worst regret?** It does not read held currents or search for a favorable edge.

```sh
clotho predict-iv-drop-guarded-regret-blend \
  --input examples/iv-drop-guarded-regret-blend/query.json --out issued.json
```

## Registered decision

The base arms, gain/zero rectangle, affine truth law, signal unit and complete signed grid have the semantics of `predict-iv-minimax-regret-blend`. Additionally require `operating_drop: {left_index, threshold, registered_tick}`. Indexing starts at zero; the operating statistic is **I[left] − I[left+1]** in acquisition order on one monotone branch. The threshold must be positive and is an absolute difference in the declared current unit, not a percentage, magnitude of current, slope or voltage threshold. There is no interpolation, scanning, joining branches or identification of physical SET/RESET. Registration must be no later than the input freeze, all qualification evidence must be available before issue, and issue precedes the future sweep. Qualification is declared, not inferred from labels or externally attested by the executable.

With `y[i]=anchor[i]+g·gain_loading[i]+z·zero_loading[i]`, subtract the two loadings *before* taking extrema over the common closed rectangle. Both endpoints of the resulting interval [L,U] are attained under the declared law. For threshold t, the truth decision is:

* `must_drop` if L ≥ t: keep only weights predicting a decrement ≥ t.
* `must_not_drop` if U < t: keep only weights predicting a decrement < t. Equality would be a false positive.
* `ambiguous` otherwise: `hold_ambiguous_drop`, even if both fixed arms agree. A point prediction cannot resolve which truth is realized.

The blend's signed edge is affine in the candidate weight λ. Thus the admissible set is empty, a closed singleton, or a single interval, with exact endpoint membership. `weight_support_cf` and `weight_endpoint_included` describe this set for determinate laws, or are null if empty; they also remain null under truth ambiguity. The algorithm minimizes the existing squared-loss regret against the better fixed arm (in squared current units) on the **closure** using its two endpoints, stationary points, and arm-equality kink. If the optimizer belongs to the interval it issues the guarded point and shared regret witness. If the interval is empty it returns `hold_no_feasible_weight`. If the unique minimum is at an excluded endpoint it reports `hold_unattained_infimum` with exact limiting weight/regret and no point curve: no real admissible λ achieves that infimum. An open cut requires different arm predictions, so the mean squared arm separation Q is positive and the regret is strictly convex. No epsilon or rounding chooses a different policy.

The unrestricted continuous weight/regret is a **counterfactual comparator**, never a replacement prediction on HOLD. Every guarded issue field is null on HOLD. Ineligible chronology or unqualified evidence also suppresses the diagnostic numbers. `*_cf` values use signed exact continued fractions with base-two partial-quotient strings. The output includes a SHA-256 of the exact input bytes, not a trusted timestamp. Output files are create-new.

## Synthetic counterexample

In the included six-knot example the first two truth currents are 1+z and z µA, z∈[−1,1]. Their decrement is exactly 1 µA; treating their marginal intervals as independent would yield [−1,3]. The two arms predict decrements of 0 and 2 µA. To preserve the inclusive 1 µA drop, λ must lie in [1/2,1]. The unrestricted optimum λ=1/102 has worst regret −1/306 µA² (slightly better than the best fixed arm) but predicts only 1/51 µA. The constrained optimum λ=1/2 predicts exactly 1 µA at a worst regret of 49/6 µA². This quantifies the price of preserving that decision, **not** an accuracy improvement.

A falsifier changes the truth anchors at knots 0, 2 and 3 to 0, 10 and 10 µA respectively. The true decrement is now 0. The unrestricted λ=50/51 would predict a false drop. The allowed set is [0,1/2); its best possible regret would require λ=1/2, exactly the value that predicts a drop. Correct output is HOLD, not an almost-half curve. These are synthetic conditional laws; neither case is device, hardware, new-process or held-lot validation.
