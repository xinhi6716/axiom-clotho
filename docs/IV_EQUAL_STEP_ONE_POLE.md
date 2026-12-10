# Four-point one-pole fixture audit

`clotho audit-iv-equal-step-one-pole --input four.json --out new.json` tests a **specified family**, not a device-memory hypothesis. It returns every compatible rate in a closed, predeclared band, including disconnected components and exact algebraic boundaries. It is retrospective: all four reports are used. Nothing is predicted at a fifth event.

## Input

```json
{
  "schema": "clotho.iv-equal-step-one-pole-query.v1",
  "case_id": "synthetic-pole",
  "signal_unit": "V",
  "qualified": true,
  "event_s": [[0,1], [1,1], [2,1], [3,1]],
  "readings": [[14,1], [15,1], [17,1], [39,2]],
  "curvature_cap": [1,8],
  "rate_band": [[1,4], [3,4]],
  "error_bounds": [
    [[0,1], [0,1]], [[0,1], [0,1]],
    [[0,1], [0,1]], [[0,1], [0,1]]
  ]
}
```

Each numerical scalar is `[signed i64 numerator, positive i64 denominator]`, not a binary64 approximation or a decimal string. `event_s` are actual event times in seconds. `signal_unit` is A or V. `curvature_cap` is in signal units per second squared, `rate_band` is dimensionless with 0 < lo ≤ hi < 1. Each closed error interval bounds **report minus modeled truth** in signal units; it may be asymmetric or not contain zero.

`qualified: true` asserts that all four events describe the same prequalified, undisturbed C² path/measurement plane and the declared affine-plus-one-pole fixture, constant spacing, fixed rate band, hard curvature cap and Cartesian error boxes apply throughout. A scalar flag cannot independently establish these physical and acquisition assumptions. Unknown error dependence should not be treated as four independently attainable extrema: a Cartesian outer box may support exclusion, but its compatibility does not imply feasibility under unknown coupling. A different switching event, finite measurement aperture, reset, unsynchronized clock or undocumented fixture needs its own model, not an invented instantaneous point.

Unqualified packets and nonpositive/unequal event spacings return a HOLD reason in `status` with no numerical payload; the latter is checked before opening the readings. An invalid schema, unknown key (including a supposed held target), malformed qualified fraction, negative M, invalid rate band or reversed error bound fails without creating output. The output must be new; it does not replace a previous artifact.

## Exactly what passes

Let k=0,1,2,3, tₖ=t₀+kh, h>0. Model

    yₖ = z(tₖ) + o + d tₖ + A rᵏ + uₖ,    |z″| ≤ M.

The offset, drift and signed amplitude are arbitrary real constants. A rate is shared by all four readings, not refitted per contrast. One may write r=exp(−h/τ), but neither τ nor the fixture amplitude is identified physically from four reports. For each r define a=y₂−2y₁+y₀, b=y₃−2y₂+y₁ and

    Φᵣ(y) = b − r a = −r y₀ + (1+2r)y₁ − (2+r)y₂ + y₃.

This linear functional annihilates all three nuisance columns. They are linearly independent: the pole has nonzero second difference (1−r)² and the other two columns are independent affine functions. Thus their span is exactly the kernel of Φᵣ. Once a path and errors give the required contrast, arbitrary o,d,A can match all four levels. This is both necessary and sufficient under the declared family, not just a necessary contrast screen.

For hard signed boxes, Φᵣ(u) fills the **closed** interval [L,U] exactly. For U use (lower₀, upper₁, lower₂, upper₃); for L reverse those choices. The same u₁,u₂ enter both second differences. Do not form the difference of two separately boxed intervals and double-count those shared errors.

For x=(t−t₀)/h let K₀ be the unit hat centered at x=1 on [0,2], and K₁ the translated hat centered at x=2. The remaining single-path contrast is the integral of h²(K₁−rK₀)z″ over x∈[0,3]. Its kernel changes sign at x=1+r/(1+r). Its absolute integral, including h², is h²(r+1/(1+r)). Write k=M h² and R=k(r+1/(1+r)). For M>0 the attained trace set is **(−R,R)**: equality would require z″ to jump between −M and +M where the kernel changes sign. Smooth approximations to the extremal sign, rescaled, attain every interior value; integrate twice to realize the path. For M=0 the attained trace set is the **closed singleton {0}**.

Consequently the pass rule is L−R < Φᵣ(y) < U+R for positive M; for zero M allow equality. The comparator allows two independently chosen second differences in [−k,k], not one C² trace, and therefore uses Rᵢ=k(1+r) with both sides **closed**. It uses the exact same four measurements, rate, and signed error supports as the joint rule.

## How to read the result

`joint_rate_set` and `independent_rate_set` are separate arrays of ordered, nonoverlapping components. The latter is a relaxation, not an alternate physical gain claim. Each component has `lower`, `upper`, `lower_attained`, `upper_attained`. A shared boundary excluded from both adjacent components is a genuine hole, even when its width is exactly zero. Empty array means no compatible rate for that family. A null array means the packet was not qualified. `status` is `compatible` or `excluded` for the joint family only.

Each endpoint or rate witness encodes **offset + root_sign × √radicand**, where `offset_cf` and `radicand_cf` use signed continued fractions `[negative,[binary partial quotients]]`. For example 1/2 is `[false,["0","10"]]`. `root_sign` is −1, 0 or +1; rational endpoints have sign 0 and radicand zero. Each nonempty family returns an exact member in `joint_rate_witness` or `independent_rate_witness`; a chosen rate does not identify a unique physical time constant. `endpoint_sides` diagnoses joint consistency at each *input band* endpoint, in order: `above`, `below`, `compatible`. It is not used as a shortcut for classifying the entire band.

The solver partitions the band at every real root of the two signed-boundary polynomials. For an affine excess m+sr before curvature, the joint boundary polynomial is (m+sr)(1+r)−k(r²+r+1). The independent polynomial is m+sr−k(1+r). Each cut point and the sign immediately to its right are determined by exact arithmetic; at a root the first nonzero derivative (if any) gives the right sign. This covers linear, constant, double-root, point-band and fully overlapping inequalities without finite grids or epsilon comparisons. Distinct quadratic radicals are sorted by sign-safe rational squaring. Every allowed point and open cell is merged only across an included common endpoint.

For the example, yₖ=10+3k+4(1/2)ᵏ; neither band endpoint works, but r=1/2 does. The joint output is the **open** interval

    ((−5+√133)/18, (−3+√149)/14).

With the same design but y=(4,3,17/8,97/64), the joint set is empty whereas the independent set is [9/16,3/4]. With M=1, y=(0,0,−5/9,−2/9) and zero error, the joint set is [1/4,1/2) ∪ (1/2,3/4]: a two-endpoint pass hides exactly one impossible rate. Constant signals and genuine fixture poles can pass. A two-pole fixture can either pass four points or fail the declared one-pole family even with no device memory. None of these synthetic controls demonstrates device hysteresis, fixture order, measured bandwidth, or out-of-sample RRAM performance.
