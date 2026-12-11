# Choose a shared-origin timestamp bundle before issuing a signed I–V prediction

`clotho plan-iv-shared-origin-clock-bundle --input QUERY.json --out NEW.json`
ranks equal-cost bundles of two or more relative past timestamps against the
worst remaining whole-curve current separation. This discrete workflow uses
only explicitly enumerated attainable worlds and gives no credit for
interpolating between them.

The registered schema is `clotho.iv-shared-origin-clock-bundle.v1`. Every
world has one vector of physical `reference_ticks` in time order and a
complete `curve_a` on the signed `grid`. Name one reusable
`origin_reference_id` and give `event_error_ticks` aligned with the
reference IDs. Errors are nonnegative hard symmetric radii of the raw clock
records: a single uncertain reading at the origin enters each difference.
The registration, issue, capture and target ticks are strictly ordered.
Physical reference ticks must precede the capture; the capture returns
records, not the target current. Qualified world exhaustiveness, bounded
event errors and equal-cost bundles must be asserted by the acquisition
contract. Fractions are `[signed numerator, positive denominator]`. The
result uses signed continued fractions whose coefficients are binary.

For a pair of alternative physical worlds let Δᵢ be the difference of
their true lags from the origin. A common whole report is possible iff the
origin-error difference lies simultaneously in [−2e₀,2e₀] and in each
[Δᵢ−2eᵢ,Δᵢ+2eᵢ]. The intersection is closed. Its midpoint can serve as
the difference at the origin, and opposite half-errors build one common
reported lag vector from the two worlds. The returned witness identifies the
worlds, worst knot, origin difference and common report vector. The maximum
separation over indistinguishable pairs is the worst conditional L∞
diameter on the registered curve. A marginal-box comparator instead checks
each lag separately; it may count incompatible origin errors as one
possible packet. Best strict improvement wins, with registered order used
for tied candidates. No observed reference packet or future response
selects the bundle.

In the synthetic example, true lags are (2,6) and (4,5), with origin
error ±1 and exact terminal timestamps. Both marginal lags can overlap, but
the pair cannot overlap with a single origin error. The full report reduces
the worst diameter from 10 A to 0 under this two-world assumption. Changing
the second lag vector to (4,8) yields common report (3,7) at the closed
boundary, so the 10 A ambiguity remains. These are not measured-device
or average-risk claims.
