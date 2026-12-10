# Can two shared calibration errors reverse an interval-forecast ranking?

**Yes, even when the candidate loses at every corner and never wins on the boundary.** This native command ranks two *already issued* central prediction intervals for a fixed, registered device roster. It does not fit calibration from held outcomes or certify a predictor. Each later held record supplies a qualified anchor. Both forecast arms see the same physical truth on row `i`:

    truth_i = anchor_i + gain_loading_i * g + offset_loading_i * b

One pair `(g,b)` applies across **all** groups and devices. Its complete allowed set is the closed rectangle `[gL,gH] × [bL,bH]`, with strictly positive gain. A line segment or singleton is legal. Use normalized dimensionless coordinates and express the anchor, both loadings and forecasts in the declared output unit. Loadings may be signed or zero. If the common law, full rectangle, per-device anchors, or independence assumptions for scoring are not qualified, do not treat the shrinking bounds as evidence. Priors requiring a slanted polygon, coupled nonlinear drift, a different pair for each row, or gain times an *uncertain* second coordinate are not represented.

## Synthetic run

From the repository root, with the native CLI built and on your path:

```sh
E=examples/shared-plane-interval-loss
clotho score-iv-shared-plane-interval-loss \
  --plan "$E/synthetic-plan.json" --seal "$E/synthetic-seal.json" \
  --held "$E/synthetic-held.json" --receipt "$E/synthetic-receipt.json" \
  --out NEW.json
```

Here the two signed truths are `x=g−2` and `y=b`, with `g∈[1,3]`, `b∈[−1,1]`. On each row the baseline predicts [−1,1] and the candidate predicts [0,0], with α=1/2. Equal-weight mean advantage is exactly **2 − 2(|x| + |y|)**. All four corners give −2 (baseline better); the entire boundary gives [−2,0]. The full coupled range is **[−2,+2]**: at the unique maximizing pair (2,0), both truths are zero and the narrower candidate wins. There are nine distinct evaluated vertices, not four. The Cartesian control also gives [−2,+2] in this separable example; the improvement over corner checking is **not** a contraction against that control. A second test gives the complementary diagnostic: two swapped arms and identical nonzero gain/offset loadings cancel at every common pair ([0,0]), while individually free row truths permit [−12,+12].

## What is computed

For each row, the fixed intervals share nominal miscoverage 0<α<1. The proper central interval score is

    S([l,u],t) = (u−l) + (2/α) max(l−t, t−u, 0).

Positive advantage is baseline score minus candidate score. Average the row differences **within each declared group, then average the group means**; no row or group is selected post hoc. The aggregate is continuous and affine on each cell of the arrangement made by the four endpoint lines per row. Extrema over each bounded closed cell occur at a vertex. The solver includes rectangle corners, intersections with its edges **and intersections of pairs of endpoint lines in its interior**. It skips zero normals and parallel pairs, normalizes coincident lines, includes degenerate supports, and compares rational values exactly. At most 16 devices (at most 68 lines including sides) bound cost. There is no grid approximation.

| Output | Meaning |
|---|---|
| `coupled_advantage_cf`, `decision` | Attained minimum and maximum under one shared pair; sign verdict uses these endpoints only. Continuity and connectedness ensure every intermediate value is possible under the declared law. |
| `witnesses` | For each endpoint: exact gain, offset, every truth in registered `row_ids` order, and achieved score. Equal values select the first vertex in lexicographic (g,b) order. |
| `corners_advantage_cf`, `boundary_advantage_cf` | Min/max over only the distinct corners, or over the entire boundary, respectively. These are diagnostics rather than valid substitutes for the coupled range. |
| `independent_advantage_cf` | Cartesian control: each row independently ranges over its exact feasible truth projection, but both arms **still see the same truth on that row**. Compute row extrema from projected endpoints and in-range forecast endpoints before equal-group aggregation. |

Exact outputs are signed continued fractions `[negative, ["binary quotient", …]]`; e.g. `[true,["10"]]` is −2. These are deterministic sensitivity bounds for this roster, not a probability interval, a new measurement, or proof of out-of-sample improvement.

## Evidence and refusal

All four artifact schemas start `clotho.iv-shared-plane-loss-` and end in `.v1`. The plan records the prior, α, loadings, interval endpoints, distinct device and row IDs, groups, feature-input digests, route, units, and issue/acquisition clock. The plan may **not** contain the later anchors. Its numeric bands, α and both loadings are validated before opening any held artifact. The plan seal and held receipt bind exact raw bytes, not normalized JSON; the example seals are synthetic, not authentication. Independent time/evidence and feature equality require qualified external records; self-declared booleans or hashes alone do not establish them.

Law registration and every ready time must strictly precede issue. Issue strictly precedes every acquisition window. Each actual acquisition must fall in its window, then acquisition ≤ availability ≤ receipt. Reordered held rows align by ID. Missing/extra devices, wrong routes, bad chronology, unqualified anchors, or unavailable evidence never become a partial or zero-loss score: a HOLD carries zero scored rows. Malformed active inputs, unknown fields, digest mismatches or an existing output path are refused; no existing file is replaced. This shares the [scalar command's](IV_SHARED_OFFSET_INTERVAL_LOSS.md) evidence gates, but its wire schemas, fields and outputs are distinct.
