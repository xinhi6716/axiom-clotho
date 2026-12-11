# Choosing a signed reference order under bounded acceleration

`plan-iv-accel-reference-order` chooses the order of three **future** signed
standard reads, before *any* report is known. It predicts which order minimizes
the worst possible radius of a later interior reference, not the center of that
reference or an I–V value of a DUT. The six alternatives are AAB, ABA, ABB, BAA,
BAB and BBA. No instrument calls or semiconductor measurements are made.

```sh
cargo run --manifest-path rust/Cargo.toml --locked -p clotho-cli -- \
  plan-iv-accel-reference-order \
  --input examples/iv-accel-reference-order/query.json --out plan.json
```

**Model and qualification.** On one unchanged, qualified standard path, latent
response is `gain * achieved_level + h(t)` with fixed gain. The derivative of
`h` is absolutely continuous and `|h''(t)| <= K` almost everywhere; there is
no bound on the initial intercept or velocity. At every enumerated tuple the
*attained*, exact levels are A < 0 < B with target C strictly between them.
Independent additive report errors fill the symmetric hard boxes ±eᵢ by time
slot. Fractional values use `[signed numerator, positive denominator]`; all
four clock coordinates per tuple are integer ticks on one named clock.
K has units report-units/tick²; the eᵢ have report units.

`reachable_ticks` is an exhaustive, preregistered **finite joint support** of
1–64 distinct `[t0,t1,t2,T]` tuples, common to every candidate order and
entirely inside the qualification validity. All alternatives within that support
are genuinely reachable; order does not adapt to a later realized tuple. A list
of corners, independently variable timing bounds, or samples of a continuous
box do **not** establish that qualification. There is no claim between tuples.
Qualify timing, transfer and independent noise from external evidence; the
software does not establish them. A false qualification, invalid scheduling
horizon, or missing K yields HOLD and no ranked orders. Non-strict/duplicate
tuples, negative declared bounds, unknown fields (including target reports) and
invalid numeric geometry in a qualified query are rejected. Never replace an
existing output with this command.

**Sharp joint objective.** For each order and one *actual tuple*, solve
Σwᵢ=1, Σwᵢxᵢ=C, Σwᵢtᵢ=T. These equations cancel unknown intercept, gain,
and linear time drift. The remaining error has Peano kernel
`P(s)=(T−s)₊−Σwᵢ(tᵢ−s)₊`. At that tuple, the latent worst radius is

```text
R(t) = Σ |wᵢ| eᵢ + K ∫ |P(s)| ds.
```

P is piecewise linear. Split at the event ticks *and interior zeros*, then
integrate each signed triangle/trapezoid exactly. The upper endpoint is attained
by anchor report errors −sign(wᵢ)eᵢ and acceleration K sign(P); the negative
choices attain the lower endpoint. The output includes those witness segments.
The raw future report radius adds the independent target error, once. Maximize
R over each complete reachable tuple, then minimize over the six orders.
Do **not** add the maximum noise term to the maximum acceleration term across
different tuples. The output includes every minimizing order, a deterministic
lexicographically first tied worst tuple per order, its tie count, and the
query-byte SHA-256. Exact numbers are signed binary continued fractions
`[negative,[binary a0,binary a1,...]]`, not floating point scores.

**Counterexample: constant curvature picks the wrong order.** For
`(A,B,C)=(-1,+1,0)`, `t=(0,Δ,2Δ,3Δ)`, all eᵢ=e>0, let κ=KΔ²/e.
The sign-swapped orders tie. The table gives the latent radius divided by e.

| Orders | Sharp for bounded time-varying curvature | Constant curvature only |
|---|---:|---:|
| AAB / BBA | 4 + (5/2)κ | 4 + (5/2)κ |
| ABA / BAB | 5/2 + (7/4)κ | 5/2 + (7/4)κ |
| BAA / ABB | 5 + (7/6)κ | 5 + (1/2)κ |

ABA and BAA cross at **κ=30/7**; a constant quadratic would instead switch at
**κ=2** because it admits only `K |∫P|`. At κ=3 the example correctly selects
ABA/BAB (31/4) over BAA/ABB (17/2). The restricted model picks BAA/ABB (13/2)
and underestimates its radius by 2. For BAA and Δ=1 the sign changes at 4/3;
the positive endpoint cannot be attained by a single constant acceleration.
At 30/7 all four orders tie under the sharp criterion. The restricted
comparison has its own maximizing tuple and is diagnostic, **not a bound** for
time-varying acceleration.

**A joint timing decision matters.** Add `[0,1,3,4]` as a second reachable
tuple (extend validity through 4; keep K=3). For BAA the two radii are 17/2
and 33/4, so 17/2 remains the true worst. Combining max noise 5 and max
drift 19/4 from different tuples gives the unattainable 39/4. ABA’s worst
becomes 59/6, so the optimal order changes to ABB/BAA. This is a synthetic
design comparison only; a real clock neither has this support nor this K by
default.

For post-acquisition forecasting from three historical reports, see
[the signed drift-center workflow](iv_drift_center.md); it shares the exact
weight and Peano calculation. The affine-only planner with rectangular time
bands solves a different problem.
