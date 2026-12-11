# When the right work and charge hide the wrong signed I–V curve

`score-iv-ridge-conditioned-curve` checks a **later, complete, ordered current trajectory** against the previously issued row-free [schedule-conditioned Ridge forecast](IV_RIDGE_CONDITIONED_MODES.md). It does not train, select a schedule by goodness of fit, or let measured currents into prediction. On the achieved mode, it reports the sharp smallest current discrepancy at the worst knot, in amperes. This is a compatibility/distance score for a declared hard family, not prediction accuracy or a statistical coverage guarantee.

```
clotho score-iv-ridge-conditioned-curve --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --evidence MODES --issue ISSUE --forecast F --receipt R --held H --out NEW.json
```

Create F with `predict-iv-ridge-conditioned-work-charge` before acquisition. Conserving the issue file alone is insufficient. A separate receipt R must bind the SHA-256 of the exact F bytes:

```json
{"schema":"clotho.iv-conditioned-curve-publication.v1","forecast_sha256":"<sha256(F)>","clock_id":"bench","available_tick":4,"independently_attested_before_sweep":true}
```

Its common-clock publication time must be at or after the registered issue and strictly before sweep start. A content hash ties the files together; it does not attest their real-world chronology. The scorer regenerates F canonically from the model plus original inputs before reading the observed trajectory. H uses the following shape; copy the actual ordered branch/µV grid, not a nominal alias:

```json
{"schema":"clotho.iv-conditioned-curve-held.v1","publication_sha256":"<sha256(R)>","forecast_sha256":"<sha256(F)>","owner":"held-1","protocol_id":"<protocol>","fixture_id":"<fixture>","clock_id":"bench","mode_id":"A","grid":[{"branch":"up","bias_uv":-1},{"branch":"up","bias_uv":1},{"branch":"down","bias_uv":1},{"branch":"down","bias_uv":-1}],"ticks":[5,6,7,9],"tick_ns":[1000000000,1],"signal_unit":"A","observed_a":[[1,1],[2,1],[2,1],[5,2]],"received_tick":9,"actual_voltage_clock_and_same_path_qualified":true}
```

The physical clock, recorded actual ticks, positive tick duration, achieved branch/voltage order and units must agree with one predeclared mode; the held packet must arrive no earlier than the last knot. The opted mode must also match its actual tick vector. Missing measurements, partial vectors, unverified chronology or a different route yield no score. Hash and schema conflicts are errors. No interpolation, missing-knot fill, branch selection or reranking of time modes occurs.

**Synthetic counterexample.** Mode A has signed voltage [−1,+1,+1,−1] µV and elapsed [0,1,2,4] s. Its fitted current atoms are the constant 1 A and 3 A trajectories. Constant 2 A gives 8 C and 2 µJ. The nonconstant [1,2,2,5/2] A has *exactly the same integrals*, and each current is inside the corresponding [1,3] A marginal. Yet its closest admissible whole curve is constant 7/4 A with maximum discrepancy **3/4 A**. The weights are 5/8 and 3/8. An independent certificate is the knot normal [−1/2,0,0,+1/2]: every admitted curve evaluates to zero, the observed one to 3/4. Conversely, an admissible individual atom whose integral pair coincides with another's must not silently disappear, so the scorer reuses **all** original atoms, not only the vertices emitted by the two-dimensional forecast.

The exact rational linear program minimizes maxⱼ |hⱼ−Σᵢ λᵢ aᵢⱼ| over nonnegative, sum-one atom weights λ. In `scored` results, the nearest full curve and the signed held-minus-nearest vector reproduce the primal upper bound. A positive score also includes a signed normal u with ||u||₁≤1 and h·u−maxᵢ aᵢ·u equal to that same distance, proving the lower bound. A finite pivot guard fails explicitly without a score. `marginal_distance_a_cf` lets each knot use its own mixture and is never a whole-curve certificate. `work_charge_compatible` checks the observed integral pair against the achieved mode's projection, not against the action's earlier proposed target. Signed work uses piecewise-linear current *and* voltage, not trapezoids of power. CF outputs retain arbitrary-width signed rational values.

Reproduce from `rust/`: `cargo test -p clotho-cli --test iv_ridge_curve_bridge_workflow held_conditioned_curve` and `cargo test -p clotho-core --lib curve_distance::tests`. The fixtures are synthetic and the tests remove training data before scoring.

For bounded, independently qualified readout uncertainty, see [signed meter error](IV_SIGNED_METER_ERROR.md).
