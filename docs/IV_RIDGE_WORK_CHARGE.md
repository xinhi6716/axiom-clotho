# Which work and charge can the same Ridge I–V forecast deliver?

A pair of independent ranges cannot answer whether a work target and a charge budget can be met *on the same sweep*. `predict-iv-ridge-work-charge` returns the complete closed convex set of jointly attainable **signed terminal work** (joules) and **net terminal charge** (coulombs) for a frozen row-free Ridge forecast. It does not refit on the target, round fitted coefficients into floating-point endpoints, or consume per-knot predictions from separate models.

```sh
clotho predict-iv-ridge-work-charge --artifact MODEL --query LIFT_QUERY --lift LIFT \
  --plan PLAN --qualification CERT --issue ISSUE --out work-charge.json
```

Use the [same plan and qualification contract](IV_RIDGE_TERMINAL_WORK.md) as the signed terminal-work command. First issue the canonical curve with `issue-iv-ridge-curve-plane`. The plan and independent certificate must agree on every ordered acquisition tick, clock identifier and positive rational nanoseconds per tick. Independent evidence must qualify the achieved trajectory, separately linear voltage and current between knots, single measurement path and full jointly admissible residual box. The latter binds the identical fitted-model digest, ordered scales and radius. A nominal sweep rate or collection of pointwise confidence intervals does not qualify. The six input files must replay the original issue exactly; do not add observed currents, independent charge bounds, or an alternate schedule.

For a segment of duration `dt` with terminal voltages and currents `v0,i0` and `v1,i1` in SI units:

- `Q = dt (i0 + i1) / 2`
- `W = dt ((2 v0 + v1) i0 + (v0 + 2 v1) i1) / 6`

Both are linear in the **same** vector of knot currents. Project the shared gain/zero support through both integrals, then add the two-dimensional line segment induced by each knot's certified error. Taking the convex hull after each sum is exact. The output's `result.vertices` gives the boundary in cyclic order, or a segment or singleton in degenerate cases. Each vertex has `work_charge_cf: [W_J, Q_C]`, a single `gain_zero_cf`, and one attaining ampere-valued `currents_cf` in the model's registered grid order. A pair is attainable if it lies in the hull, not just in its coordinate-wise bounding box. Values are exact signed continued fractions. An ineligible or unqualified issue has `result: null`; inconsistent clock, stale issue or forged plan is rejected without writing a new file.

**Reproducible synthetic contrast.** On a registered voltage path [−1,+1,+1,−1] µV with segment durations [1,1,2] seconds, the two ramp segments average zero voltage and the middle second dwells at +1 µV. If a fitted shared-gain model issues any constant current from 1 to 2 A and zero additional error, the exact region is the line from (1 µJ, 4 C) to (2 µJ, 8 C). Reading the two margins independently would wrongly admit (2 µJ, 4 C). With independent per-knot hard errors of ±1 A, it becomes a polygon: the emitted vertices and witness curves can be checked against all 32 support-endpoint/error-sign combinations instead of assuming the box corners are reachable.

Run `cargo test -p clotho-cli --test iv_ridge_curve_bridge_workflow work_charge` from `rust/` for these two examples, a fitted coefficient exceeding 128 bits, and certificate failure cases. The examples are arithmetic checks, not measured-device performance. Charge can cancel across a sweep; neither net charge nor signed work measures dissipation or memory-state power by itself.
