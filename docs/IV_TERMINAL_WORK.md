# Predict signed terminal work on a qualified complete time grid

Use `predict-iv-terminal-work` for the signed quantity
$W=\int V(t) I(t)\,dt$ (joules), with a physically qualified model in
which **voltage and current separately** interpolate linearly between all
chronological knots. For a prediction, the target schedule is a registered
conditional assumption: if the actual route, interpolation model,
acquisition order, or achieved times differ, do not use the result.
This is not a bound for an arbitrarily unobserved waveform. Negative
signed work is allowed. It is not absolute dissipation, switching energy
in isolation, or the oriented area of an I–V loop.

With duration $h$, the segment's left and right current coefficients are
$h(2V_L+V_R)/6$ and $h(V_L+2V_R)/6$, respectively. Integrating the product
of two linear functions exactly is not trapezoidal integration of their
endpoint products: two unit ramps integrate to 1/3, not 1/2. The CLI
uses registered $µ$V, a rational nanoseconds-per-tick value, and A or µA;
the emitted weights convert the named current unit directly to joules.

The forecast uses an affine current at each node with one shared positive
gain and signed zero in a qualified convex polygon, plus a simultaneous
Cartesian hard residual box. Residual extrema use the signs of the
integral weights. The common parameters use one polygon vertex per
endpoint. A relaxed comparator lets every knot choose its own vertex;
its additional width is not jointly realizable. Each sharp endpoint
comes with one common gain/zero pair and an entire witness current grid.
These are mathematical witnesses and not new readings.

```sh
clotho predict-iv-terminal-work \
  --input examples/iv-terminal-work/query.json --out /tmp/issued-work.json
```

The synthetic example has a time schedule with zero signed voltage integral and a
common constant gain loading. That loading cancels exactly, giving
419/120 J in the signed integral, while it does not cancel when knot intervals are
combined independently. No held current can be included in a query.
Clock or family qualification missing at issue yields HOLD.
