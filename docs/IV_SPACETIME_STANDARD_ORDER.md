# Choose a four-standard order for the target **and** its forecast time

`plan-iv-spacetime-standard-order --input QUERY.json --out NEW.json` compares
certified candidate orders and mirror radii without reading any outcomes. All
candidates consume exactly the same four time slots and use the same Cartesian
per-node hard errors, not cheaper slots or unequal repeat counts. Node indices
are `[-1,+1,-r,+r]`; the permutation states which reference occupies each
chronological slot. Units are A or V of response per normalized spatial
coordinate; the signed drift slope is in response units per declared clock
tick. See the [complete runnable query](../examples/iv-spacetime-standard-order/query.json).

Assume the **same qualified** transfer on the registered interval has
`f(x,t) = s(x) + b t` with a single b throughout. Any constant part of the
time drift is absorbed into s. Require an independent bound B4 on the fourth
spatial derivative of s, and joint hard error radii e_i. For target u at
time T let L_i(u) be the four spatial Lagrange weights, t_i the attained
time assigned to node i, and ω(u) the monic node polynomial. The sharp
error relative to interpolating the four future reports has support

    D = T − Σ_i L_i(u) t_i
    D [b_low,b_high] + [−R0,+R0],
    R0 = Σ_i |L_i(u)| e_i + B4 |ω(u)| / 24.

The term D is signed and the slope times D is sorted before issue. A known
nonzero drift can thus contribute a nonzero center correction and *zero*
additional uncertainty. For an unbounded affine slope, only exact D=0 permits
a finite envelope. At a single node there is generally still drift between
its read and the forecast; spatial interpolation alone does not remove it.

Each endpoint is attainable under the declared product model: choose the
appropriate slope endpoint and signed error corners, interpolate a cubic
through compatible true reference values minus b t_i, and add a signed
B4/24 multiple of ω to saturate the spatial allowance. With unbounded b the
same four reports allow unbounded target values whenever D≠0. These proofs
are pointwise: do not combine separately attained witnesses across targets.
For each finite candidate the reported objective is the largest product
of a target's positive importance and its sharp minimax radius after the
known midpoint correction. All exact finite ties are returned. If every
candidate has at least one unbounded target, no winning schedule is issued.

**Same-budget counterexample.** At r=1/2 and u=0 the weights in node order
are [−1/6,−1/6,2/3,2/3]. At fixed slots [1,3,7,9] before T=10, assigning
the two endpoints first gives weighted time 10: the unknown slope cancels.
Reversing the assignment gives weighted time 0. At B4=24 and zero read
error only the first reaches the finite radius 1/4. Magnitude alone does
not qualify this result: an x-dependent time term x t can hide a −1/3
change at u=0 by subtracting the cubic interpolant through x_i t_i at
the four knots, leaving all four reported values zero. Thus unknown
time-by-reference coupling requires HOLD despite perfect nominal identity.

The candidate list is finite: a planning certificate for the complete
radius/order/time tuple, registered on the same path and clock before the
decision, is required for **every** submitted candidate. One mismatched
route, missing clock, late certificate, or unsupported schedule withholds
the comparison rather than silently changing its candidate set. A successful
plan is conditional on independently achieved scheduled levels and timestamps
and the declared model; it does not verify acquisition, authorize hardware
actions, infer drift from four reports, or claim measured-device performance.

**Clock precision.** `exact_acquisition_and_prediction_ticks_qualified` must
independently certify the physical acquisition instant for **each node in
each candidate** and the target instant on this clock, with no hidden skew,
latency or rounding inside timestamp bins. This is not implied by sharing
a clock or by the availability of an order. If actual instants are known
only within bins, leave this qualification false: the model deliberately
withholds the forecast design instead of treating the bin centers as exact.
In the example, an unobserved +1/8-tick shift of the forecast alone changes
the canceled temporal sensitivity from 0 to 1/8; with unbounded slope no
finite operating radius remains. Bounded-time jitter is not modeled here.
