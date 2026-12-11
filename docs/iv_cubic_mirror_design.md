# Choose two mirror standards for the actual forecast targets

`plan-iv-cubic-mirror-design --input QUERY.json --out NEW.json` compares
candidate four-read plans at `[-1,+1,-r,+r]`. It minimizes the worst
**pointwise** fixture-response error over the declared grid, not error in the
cubic coefficient. It never reads reported outcomes. Levels are in the same
normalized signed stimulus coordinate, not time. The four error entries are
absolute bounds in response units, in node order. The fourth derivative bound
is for the same path and normalized coordinate throughout [-1,1] and must be
externally qualified; setting it to zero asserts cubic response on that span.
Physical path identity does not establish temporal stationarity. Explicit
`common_transfer_through_predict_qualified` means the reads and prediction
share one reference transfer through the forecast time, allowing only
temporal deviations already enclosed in the qualified joint hard error box.

```json
{"schema":"clotho.iv-cubic-mirror-design.v1","path_id":"fixture-17","same_path_qualified":true,"common_transfer_through_predict_qualified":true,"cartesian_standard_error_qualified":true,"derivative_bound_qualified":true,"radii":[[1,3],[1,2]],"targets":[[0,1],[-3,4],[3,4]],"errors":[[1,100],[1,100],[1,100],[1,100]],"fourth_derivative_abs":[0,1]}
```

For target x, cardinal weights L_i and ordered read noise e_i, the error is
`sum |L_i(x)| e_i + (B4/24)|product(x-node_i)|`. The interpolation remainder
is the classical [Lagrange remainder](https://dlmf.nist.gov/3.3.E5).
This pointwise worst case is attained: pick opposite or equal read-noise
endpoints according to cardinal signs, and match the remainder sign with
a quartic proportional to the node polynomial. The certified class imposes no
additional monotonicity, gain or derivative constraints. Consequently witness
choices need not agree across target points; a joint band support or yield
probability does not follow. Selection is exact over the supplied finite
target/candidate sets, not over a continuous or unmeasured region.

With the example, ±1/3 minimizes radius (827/51200) over these targets, beating
the ±1/2 coefficient-oriented design (1/60). With zero read noise and zero
bound all declared candidates tie. False qualification flags yield HOLD, not
substituted nominal calibration. This planner does not establish same-path
stability or cause any reads.
