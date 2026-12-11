# Is a current drop guaranteed at some registered adjacent pair?

Use this prediction when the **location can vary** but the action depends on whether *some* pair in one frozen sweep window shows a signed decrement of at least a specified size. The only input curve is an already issued [two-factor curve family](iv_curve_plane.md). No target observation is read, no ordinate is fitted, and no hypothetical interpolation or branch join is scored.

## Run the synthetic control

From repository root; results are create-new:

```sh
d=examples/iv_window_drop
clotho issue-iv-curve-plane --input "$d/plan.json" --out issued.json
clotho predict-iv-window-drop --plan "$d/plan.json" --issue issued.json \
  --input "$d/action.json" --out decision.json
```

The three centers at +0.1, +0.2 and +0.3 V are `2+8g, 1+8g−z, 8g` µA. The hard rectangular residual is ±0.25 µA at each knot, with a common `g∈[1,2], z∈[−1,1]` for the curve. Each **particular** edge can drop anywhere in [−0.5, 2.5] µA. Yet **some** edge must drop by at least 0.75 µA. The sharp range of the *largest* adjacent drop is [0.75, 2.5] µA, not the independent-knot result [−3.25, 10.5]. The declared `ge` threshold of 0.75 gives `must_hit`; `gt` at 0.75 gives `abstain`. At 2.5, `ge` abstains and `gt` is impossible. To try a different rule, freeze a **new** contract and reissue; it cannot reinterpret the same plan bytes as a different prospective decision.

## Contract and interpretation

* The zero-based inclusive `window=[L,R]` contains 2–9 consecutive **registered** knots on a single monotone acquired branch; knot order is acquisition order, not sorted voltage. Current difference is signed `Iᵢ−Iᵢ₊₁` in the issued signal unit. It is not absolute current, a normalized slope, or a crossing of an absolute current level. A negative largest drop is possible. Unequal voltage spacing is allowed; the statistic then remains an *increment*, not a derivative.
* Put `window, threshold, comparison, registered_tick, joint_residual_box_qualified` in the plan's `window_drop_contract` **before issuance**. Copy the same fields to the action with schema, raw-byte plan SHA-256, owner and fixture. The command replays the original deterministic issue byte-for-byte. Changed window/threshold, target fields, wrong fixture, altered issue bytes and branch joins are errors, not abstentions. Legacy plans without a frozen action, late registration, unqualified clocks/transfer, or an uncertified box yield HOLD with no numbers. Local ticks and qualification flags are declared evidence, not a trusted time-stamping authority.
* Conditional support: the residual at knot i is in ±`scaleᵢ × radius`; the joint feasible set at fixed `(g,z)` is the **entire Cartesian residual box**. This means feasible combinations, not stochastic independence. A certified outer envelope alone permits conservative guaranteed/impossible statements, but does not establish sharpness/witness attainability; if only such an envelope, a marginal interval, or an empirical coverage rate is available, the box flag must be false. The optional sharply coupled gain/zero hull must come from the base plan and applies to the **whole** window. No residual bound or physical gain/zero law is inferred by the action.
* `joint` and `independent_knots` give exact bounds/decisions. `edges` preserve indices and voltage pairs; `joint_witnesses` give one shared parameter pair and actual knot currents for each endpoint, lower then upper. `*_cf` is the repo's signed exact continued fraction: [negative, binary-encoded unsigned quotient strings]. `must_hit` means all admissible curves satisfy the frozen rule, `impossible` none do, and `abstain` otherwise. Witness currents are mathematical constructions, not measured data.

## Why the minimax bound is sharp

Write `θ=(g,z)`, and let `lᵢ(θ),uᵢ(θ)` be the lower and upper current at each knot. For fixed θ, the maximum signed drop can be ≤d exactly when every `lᵢ−uⱼ ≤ (j−i)d` for i<j. Necessity follows by summing consecutive drop inequalities. For sufficiency start at `y_L=l_L`, then `yⱼ=max(lⱼ,yⱼ₋₁−d)`; the same inequalities ensure every chosen current is ≤ its upper bound. Consequently the smallest possible peak drop at θ is the maximum of those pairwise affine quotients. Minimize this convex piecewise-linear function on the declared **closed hull**, not just its original vertices: clip a dominance cell for each affine quotient and minimize on its surviving vertices, retaining the common attaining pair. In contrast the largest possible peak is simply the maximum of `uᵢ(θ)−lᵢ₊₁(θ)` over original hull vertices and adjacent pairs. Both endpoints have simultaneously feasible witnesses. The domain is convex and the maximum of adjacent differences continuous, so no attainable values are skipped between these endpoints.

The independent-knot comparator replaces each interval by its projection over the hull and solves the same signed problem, still using one middle current per realization. It is a diagnostic relaxation, not a second physical model or a forecast under independent hardware. This example demonstrates an exact conditional action, **not** device accuracy, physical SET/RESET, sensing power, unobserved waveform behavior, or a benchmark gain.
