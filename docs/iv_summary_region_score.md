# Sealed score for two registered I–V summaries

This scores two named-by-position linear functionals of the **same ordered future branch**, not the entire held curve. Supply a weight pair per knot in the original order. Each held current enters both functionals exactly once. Negative, overlapping, dependent and zero weights are legal. Both reporting axes use the registered current unit with dimensionless weights; the result does not integrate between acquisition knots.

Use the synthetic `examples/summary-region-score/{plan,held}.json` and the seal and receipt schemas in [the whole-curve workflow](iv_affine_curve_score.md). Commands never overwrite:

```sh
clotho freeze-iv-summary-region --input plan.json --out forecast.json
clotho score-iv-summary-region --prediction forecast.json --seal seal.json \
  --input held.json --receipt receipt.json --out score.json
```

The issue contains the exact convex hull, registered coefficient matrix, route, units, operator, and acquisition roster. An independent log must bind the exact issue bytes before the first held acquisition; a separate held receipt binds the exact held bytes after the last reading becomes available. SHA-256 fingerprints are not signatures or evidence that an attestation is truthful. The synthetic fixture and template clocks are not metrology evidence. The weight-registration window must end strictly before the calibration-ready window; this earlier event is an external qualification, not proved by the issue digest. A legitimate plan uses three to sixteen earlier distinct calibration voltages and two to sixteen strictly increasing knots on one distinct branch, disjoint from earlier voltages.

## What counts

Let `W` be the frozen two-column weight matrix, `P` the sharp forecast set for `WᵀD` using a single shared affine gain and offset, and `H` the product of qualified held per-knot hard intervals. For each held knot add its weighted interval as a segment to the observed polygon. Its exact image is `Z = WᵀH`, a zonotope. Intersect `P` with its closed halfplanes using rational arithmetic; lines and points retain their closed endpoints. A compatible result supplies a point common to both polygons. Rejection means the two **summaries** cannot agree under these assumptions. It does not identify a physical mechanism. A pass may hide severe full-curve error; use the separate curve score when individual knots matter. Wider held uncertainties make compatibility easier. It is not a calibration rate or proof of accuracy.

In the example, `(D₁,D₂)=(g,g)`, `1≤g≤2`, whereas the independently held values are `(1,2)`: both axes fit and the pair does not. Held `(2,2)` touches the included endpoint. More subtly, with weights `(1,1),(0,1)`, forecast `(g,2g)` and uncertain observations `(d,d)` for `1≤d≤2` have overlapping bounding rectangles but no common point. The score uses the exact held shape, not that rectangle.

Missing or mismatched receipts, clocks, route, roster, or active observations cannot become misses; the report preserves one registered pair and every planned knot as unscored for eligible HOLD statuses. Missing held files may be omitted with their flags. Fingerprint mismatches, malformed active inputs and changed canonical forecast bytes are invalid operations and write no score. Unknown or shared errors between held knots are not a Cartesian box; qualify a valid joint product before use. No hardware or empirical transfer claim.
