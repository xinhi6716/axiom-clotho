# Use a past timing read to forecast the entire signed I–V sweep

First run `plan-iv-continuous-clock-probe --input PLAN --out DESIGN`. That
frozen plan describes joint attainable reference times and entire signed curves
in amperes, not separate pools of per-knot observations. The canonical design
must select a probe. Register its bytes, physical owner and future sweep on an
independent clock **before capture**. After one unconditionally captured past
lag, run:

```sh
clotho predict-iv-clock-fiber-curve --plan PLAN --design DESIGN --input READ --receipt RECEIPT --out FORECAST
```

Use the schema illustrated by the end-to-end test `iv_clock_fiber_workflow`
and the public synthetic plan in `examples/iv-clock-fiber-curve/plan.json`.
The read and independent receipt bind the actual winning probe, owner, sweep,
registered path and clock, acquisition and as-of ticks, and exact byte digests.
A missing, selected, mistimed or renamed capture cannot issue. The reader
does not authenticate an instrument, generate acquisition credentials, or turn
simulation into a measured model.

For reported lag r and error e the admissible true lags are the **closed**
interval [r−e,r+e]. Each retained mode is exactly the convex hull of its listed
full-curve generators, conditional on a truly exhaustive, jointly attainable
source hull and the registered timing-error support. A generator carries the
indices of two original vertices and the weight on the second; the same mixture
produces the timing and **all** signed currents. In barycentric coordinates the
mode is a simplex intersected by two parallel halfspaces. Its new corners lie
on original simplex edges. Listing every crossed vertex pair thus includes
all corners. Extra projected generators are attainable and stay in their own
mode. The knot bounds refer to these complete witnesses; taking the envelope
corner assembled from different generators, or averaging different modes, is
not justified. An empty mode remains explicit; an entirely inconsistent
timing reading yields HOLD. An over-budget exact report fails without a partial
file or a sampled estimate.

In the supplied synthetic example, a lag of 10±0.5 leaves two possible
families: an anticorrelated curve from the `shape` mode and a constant 6 A
curve from the `flat` mode. The 30 A `far` mode disappears. In the first
family both opening-branch knots individually span 1.5–2.5 A, but their sum
is always 4 A. Seeing both at 2.5 A is impossible in that family.

## Check the attained sweep against that forecast

```sh
clotho score-iv-clock-fiber-curve --plan PLAN --design DESIGN --input READ --receipt RECEIPT --forecast FORECAST --publication SEAL --held HELD --out SCORE
```

This distinct post-sweep operation replays the exact canonical forecast,
verifies an independent pre-sweep publication receipt, and only then reads
held currents. The held measurement must match the same physical owner,
sweep, signed protocol, path, clock, and actual start. Missing currents are
not zero. It computes the sharp L∞ distance in amperes to **each nonempty
component separately**, and returns the minimum over components. A nonzero
component distance comes with a separating normal; a nearest witness has
one set of generator weights, corresponding original vertex weights, one
attained true clock lag and the complete nearest curve. No straight line is
drawn across different modes. A zero says the data are *compatible*, not that
the true mode was identified. The held trace here is a stated point; this is
not a meter-error calibration.

For the illustrative plan and read above, [2.5,2.5,−1.5,−1.5] A lies inside
the shape mode's four marginal bands but its closest complete curve is
[2,2,−2,−2] A at lag 10; the sharp distance is 0.5 A. No individual knot
alone exposes this conflict.
