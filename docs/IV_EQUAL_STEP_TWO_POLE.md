# Five attained reads with two independently fixed fixture poles

Use the command to challenge a fixture model, not to infer memory from its failure:

```sh
clotho audit-iv-equal-step-two-pole \
  --input examples/equal-step-two-pole/pure-fixture.json --out audit-new.json
```

V1 requires five equally spaced, strictly ordered achieved *point* ticks on one undisturbed route, a positive seconds-per-tick conversion, two distinct ratios in `(0,1)` per **achieved spacing**, and a nonnegative hard curvature cap. Each signed error pair is an additive report-minus-signal bound, jointly qualified on the same measurement plane. Values are exact `[i64 numerator, positive i64 denominator]`; certificate entries encode exact continued fractions, not rounded decimal comparisons. Missing input and unqualified assumptions return HOLD with no numeric certificate. Malformed active inputs are refused. Qualification flags assert conditions supplied by the caller; the command cannot establish them. Pole ratios must be locked from an independent reference; fitting them to these reports would invalidate this comparison.

The model is `y_k=z(t_k)+o+d t_k+A r^k+B s^k+u_k`, with a single C² path satisfying `|z''|≤M`. The coefficient vector `w` is the expansion of `(x−1)^2(x−r)(x−s)` in increasing powers and ends in 1. Its four nuisance columns are independent: after two differences, the first two values of distinct exponential sequences form a nondegenerate two-by-two system. Thus any five-vector with zero contrast is in their span. With achieved spacing `h`, the Peano kernel values at the five knots are `h·(0,rs,−(r+s),1,0)`; exact segment integration gives the radius `M∫|K|`. Both sign reversals lie strictly inside segments, so the extremizing discontinuous curvature is not allowed. Interior values can be realized by smoothing and scaling; the two endpoints are **open** if `M>0`, **closed** if `M=0`. A closed Cartesian error box is projected once through the same stencil, preserving asymmetry and endpoint topology.

The fair relaxed baseline instead gives each of the three second differences its own C² path, admits a closed radius of `Mh²(1+r+s+rs)`, and uses the identical signed-error projection. For `r=1/4,s=1/2,h=M=1`, the zero-prefix joint interval is `(−75/56,75/56)` vs relaxed `[−15/8,15/8]`. The algebraic conditional fifth support uses only the first four reports and the prequalified future error box; the route reads all five values and is **retrospective**, not an issue timestamp or a free-running forecast.

The executable example is purely fixture-generated: `(1/4)^k+(3/4)^k`. Its first four points also admit one fitted pole at `3/10`, but that one-pole fit misses the fifth by `9/640`. Two fixed fixture poles explain all five. This is not proof of a particular fixture or device mechanism: even the two-pole exclusion could reflect wrong rates, unsupported acquisition timing, a third mode, or violation of the declared curvature/error contract. No real device or aperture averages were used.
