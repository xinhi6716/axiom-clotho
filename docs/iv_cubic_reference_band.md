# Forecast the fixture response after four achieved standards

`predict-iv-cubic-reference-band --input QUERY.json --out NEW.json` uses the
same four signed normalized nodes `[-1,+1,-r,+r]` as the
[mirror planner](iv_cubic_mirror_design.md), but now needs a report at each.
See [the complete alias example](../examples/iv_cubic_reference_band/quartic_alias.json).
Each read requires its own registered reference identity, achieved coordinate,
event and receipt on the declared clock, and qualified independent attainment.
Missing, unqualified, mismatched or post-forecast evidence does not produce
numeric support. A declared plan tick is not independently verified by the tool.

Physical path identity and a spatial derivative bound do not imply temporal
stability. The reads must share the forecast transfer across acquisition and
forecast times; any drift must already be bounded by the certified Cartesian
error model. If this is not independently qualified, set to false or omit
`common_transfer_through_predict_qualified`: the command withholds output.
For example, on the same path, a temporal offset
`(t-3)(t-4)(t-5)(t-6)/3024` agrees with zero readings at ticks 3–6 and has
zero fourth derivative in x, but changes the tick-12 forecast by +1 A.

At each target, the center interpolates the four reports. The hard outer radius
combines bounded additive read error and the classical interpolation remainder
using the certified normalized fourth-derivative bound, not a fitted derivative
or a statistic estimated from four points. Each emitted endpoint witness is
constructive: interpolate through reported values minus the witness read errors,
then add the witness coefficient times the monic four-node polynomial. Witnesses
are per target and do not form a simultaneous multi-target possible set.
The result forecasts a response in the given measurement plane, not inverse DUT
deembedding, transfer to another fixture, or uniform stochastic coverage.

All four exact zero reports in the example are compatible with
`±(x²−1)(x²−1/4)`. At zero the attainable support is [-1/4,+1/4] A, even though
cubic interpolation reports zero and every standard agrees. At the actually
read +1/2 level the support is the zero singleton. The threshold is strict
on either side: equality at either supported endpoint remains undecided.
