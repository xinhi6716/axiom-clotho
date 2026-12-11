# Choose one feasible curve under a common two-factor uncertainty set

`predict-iv-minimax-curve-center` takes a complete signed current family
and a nominated feasible parameter pair prior to acquisition. Its input
is a convex hull of up to 16 gain/zero points, not independent knob choices
at each curve knot. A separate qualification must cover the **complete
affine target family without additional residuals**. If residuals remain,
measurement timing changes, or only coordinatewise bounds are known,
this command does not certify the actual error. It does not consume a
held curve, relabel an old forecast, or prove the external qualification.

For current $y_k=a_k+u_k g+v_k z$, mean squared discrepancy equals
the squared distance in the Gram metric of the vectors $(u_k,v_k)$.
Convexity makes the worst-case true curve attain its loss at a hull
vertex. In a metric space of dimension at most two, the minimum
enclosing ball of those images is supported by one coincident point,
two diameter endpoints, or three points whose circumcenter lies inside
their image triangle. Its center is in the convex hull, so the same
solution is available as one feasible shared parameter pair. Degenerate
rank reduces to a segment or point. The implementation evaluates these
rational candidates and returns the nominal and robust squared bounds
and one actual worst-case curve witness, without a sampled search.
Squared bounds have squared signal units; no probabilistic confidence
is implied. All exact values use binary continued fractions.

```sh
clotho predict-iv-minimax-curve-center \
  --input examples/iv-minimax-curve-center/query.json --out /tmp/center.json
```

The synthetic parameter triangle (1,0), (5,0), (3,3) with equal metric
weight on both independent factors gives the strict three-support center
(3,5/6), lowering worst mean squared discrepancy from 8 to 169/72 µA²
relative to the declared nominal (1,0). The optimized curve is not
a claim about silicon or mean expected performance.
