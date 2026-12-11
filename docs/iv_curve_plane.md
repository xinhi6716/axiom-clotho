# Score a signed I–V curve under one gain and one zero

A per-knot error bar answers “could *some* fixture explain this reading?” This command asks “could the **same** fixture explain the complete curve?” Unlike a one-gain interval, the support can be a slanted gain/zero polygon, and the sensitivity to zero need not be constant over the registered knots.

For any point (g,z) in **P**, knot j has center

    m_j = base_j + gain_loading_j * g + zero_loading_j * z.
    |y_j − m_j| ≤ radius * scale_j   for every j, simultaneously.

**P** is the closed convex hull of 1–32 distinct, independently qualified exact support points. Gain is positive; zero is signed. Distinct points on a segment and singleton calibrations are supported. Interior points are redundant. If only isolated regimes are known to be possible, do not assert their entire convex hull is admissible. The radius and positive scales are registered before issue. This is not an estimate of a calibration from held values, a fitted noise distribution or a coverage probability.

## An interior miss that every pair of readings conceals

[The example plan](../examples/iv_curve_plane/plan.json) has 1 ≤ g ≤ 3 and −1 ≤ z ≤ 1 in the zero coordinate. Write x=g−2. Four registered centers are x, z, x+z and 0 µA; the held currents are 0, 0, 1 and 0 µA. At radius zero every individual knot **and even every pair** is compatible. One pair demands x=z=0, another demands (x,z)=(0,1). They are not interchangeable witnesses.

The minimum normalized radius for a complete curve is **1/3**, attained only at (g,z)=(7/3,1/3). Indeed, if the first two observations have absolute residuals ≤r then x+z≤2r. The third needs x+z≥1−r. Thus 3r≥1, with equality at x=z=1/3. The limiting point is strictly inside the prior, so testing only its vertices fails.

From the repository root, using a built native binary and fresh destination files:

```sh
D=examples/iv_curve_plane
clotho issue-iv-curve-plane --input "$D/plan.json" --out issue.json
# Record the actual issue digest independently before obtaining observations.
H=$(sha256sum issue.json | cut -d' ' -f1)
jq --arg h "$H" '.issue_sha256=$h' "$D/held-template.json" > held.json
clotho score-iv-curve-plane --plan "$D/plan.json" --issue issue.json --input held.json --out score.json
```

## Inputs and outputs

* The label-free plan freezes an owner, fixture, protocol, signal unit (A or uA), ordered grid, support, per-knot planes, scales and radius. Gain and zero-loading are dimensionless; zero, base, gain-loading and scale use the declared current unit. The radius and losses are dimensionless. All physical numbers are integer pairs `[signed_i64, positive_i64]`, not JSON decimal literals.
* Use 4–32 predeclared knots on unique, contiguous monotone branches, including positive and negative bias and both sweep directions. Bias is in integer microvolts. The same voltage on different branches denotes different coordinates. Nothing is interpolated, sorted or dropped. The transfer is qualified over the entire shared sweep and the support and coefficients may not depend on its outcomes.
* The shared clock must satisfy `design_frozen_tick ≤ inputs_ready_tick < issue_tick < sweep_start_tick < sweep_end_tick ≤ valid_through_tick`. The held receipt repeats the owner, fixture and identical ordered grid, references the exact issue SHA-256, and must be available no earlier than the sweep end. The score replays the plan and checks the issue byte for byte. Hashes do not authenticate event timing, identity or same-path evidence; keep external receipts.
* `projection_cf` is sharp per knot only. `required_radius_cf` is the true joint distance; `separate_required_radius_cf` deliberately allows a new pair at each knot. The convex hull of `optimal_support_cf` is the **entire set** of minimizing gain/zero pairs. `issued_support_cf` gives the compatible set at the original radius; an empty list is a miss. For each nonempty support the vertices are in counterclockwise order from its lexicographic minimum, or ordered endpoints for a segment. The first minimizing vertex gives `witness_pair_cf`, the actual center vector, and its signed current residuals. An optimum is a diagnostic, **not** permission to reissue with the fitted radius.
* Each scalar suffixed “cf” is `[negative, [binary_partial_quotients...]]` in the existing exact wire convention. Nonqualified/expired issuance or a known different held path returns HOLD, not a pass or miss. Invalid active inputs, overwritten output paths or edited artifacts are refused. Neither the controls nor their tests use measured-device results.

## How the exact minimum is obtained

Construct both signed residual planes ±(m_j−y_j)/scale_j. On the closed region where one plane dominates all the others, their maximum is precisely that plane. Intersect the prior polygon with these linear dominance halfplanes and minimize that affine function at the vertices of each nonempty cell. Ties, segments and singletons are retained. The smallest of the cell minima is attained; there is no gridding, rotation assumption or binary64 rounding. Intersect the **original joint prior** with every residual strip at that radius to recover the complete set of minimizers. Repeating the intersection at the preregistered radius yields the independent acceptance decision. In contrast, the per-knot diagnostic takes each knot's exact projection on P before combining its error, so it may be strictly smaller.

A preregistered [window-drop action](iv_window_drop.md) can use this issued family before a held curve exists. It tests whether **some** consecutive pair within one branch must exhibit a specified signed current decrement, without requiring the same pair to do so in every admissible curve.
