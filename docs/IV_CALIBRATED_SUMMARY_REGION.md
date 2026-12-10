# Exact joint support for two predeclared I–V summaries

```sh
clotho predict-iv-calibrated-summary-region \
  --input examples/calibrated-summary-region/shared-line.json --out new-result.json
```

The same positive gain and signed offset apply to **every** registered future knot. Given the calibrated pair `p=(g,b)`, the future report at knot i is in the closed interval
`[Llo_i+g Rlo_i+b, Lhi_i+g Rhi_i+b]`. Earlier jointly qualified calibration rows restrict p: their device interval must intersect the same formula's interval. At least an independently qualified gain/offset box is required; earlier rows may be empty or may further tighten it. Input accepts 2–16 strictly increasing planned voltages on one qualified route, up to 16 earlier rows, exact rational signed predeclared weights, and a strictly prospective registration/availability clock. It does not inspect target device readouts, authenticate timing or calibrate the instrument. Prior and target voltage identities must be distinct. No implicit extrapolation or interpolation.

A real forecast may be a point, segment or polygon. Each exact hull vertex is paired with **one** calibrated g,b and a complete feasible knot vector attaining it. Its axis limits alone are not a joint report. Example: do not treat either [1,2] coordinate bound as an independent choice. The same two identical reference inputs in the example give the line `(1,1)→(2,2)`; the independent rectangle wrongly admits (1,2). For fixed g,b and summing `(D0+D2,D1+D2)` with independent unit boxes for D0,D1,D2, the image is the hexagon `(0,0),(1,0),(2,1),(2,2),(1,2),(0,1)`. These are synthetic scenarios, not silicon predictions.

The proof does not enumerate all `2^n` corners. Conditioning on p gives an affine origin plus a sum of line segments parallel to the fixed two-component coefficient vectors. In any projected support direction the maximizing endpoint signs are constant inside the angular sectors cut by their perpendiculars. For each sector, the projected extremum is affine in p and therefore attains a maximum at a calibration polygon vertex. Collect the corresponding projected points and their common witnesses and take the exact convex hull. This gives the entire image: the underlying constraints in (g,b,D) are closed affine inequalities on a bounded region, so their image is convex and every mixture is attained. Results are exact signed binary continued fractions; 2D vertices are counterclockwise from the lexicographic minimum, segments list endpoints lexicographically, and no float threshold makes a thin region disappear.

Weights stand for a predeclared linear summary of the registered knots. Do not treat them as an energy integral without the corresponding acquisition physics and units. A provenance flag asserts a qualification; it does not establish truthful time, compatible loading, stable material, or independent Cartesian realizability.
