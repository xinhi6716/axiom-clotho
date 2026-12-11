# Predict simultaneous current rail membership, not per-knot feasibility
`predict-iv-curve-rail-support` evaluates frozen, inclusive current bands
on every signed knot. All knots share one qualified convex calibration
support and a simultaneous Cartesian hard residual box; held values are
not inputs. Unknown qualification or late registration produces HOLD.

By intersecting each "lowest possible current is no higher than the
rail's upper bound" and "highest possible current is no lower than
its lower bound" half-plane, obtain the exact set of shared parameters
from which a whole in-rail curve can be made. At a feasible parameter,
intersect each residual interval with its rail to replay a simultaneous
witness. Compare every full extremum with its rail for `all`; use `none`
when the common support is empty, and `some` otherwise. A successful
test of independent projected windows alone does not ensure a common
curve.

In the synthetic fixture the first two knot currents have the same
shared gain. Both individual intervals meet their rails, but one knot
needs gain ≥7/4 and the other ≤5/4. No common parameter survives.
This is a conditional prospective forecast, not hardware compliance
verification or permission to operate an instrument.
