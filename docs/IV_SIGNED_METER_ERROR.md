# What can a later signed I–V measurement rule out?

A readout is not the true current. Add `--error-contract E` to [the row-free, schedule-conditioned complete-curve scorer](IV_RIDGE_HELD_CONDITIONED_CURVE.md) to score a *set of possible true trajectories*, rather than comparing the indicated vector alone. The previous point-reading command and receipt still work unchanged. No training or outcome-dependent selection of the error model is performed.

Before the forecast is scored, preregister E on the same achieved route and ordered signed knot grid as the forecast. `lower_a` and `upper_a` are closed signed bounds on **true minus indicated current** in amperes, one per knot. They can be unequal, entirely positive or negative, or identical. The box declares every joint choice inside these bounds admissible for this comparison. Do not use this support for known correlated offset errors. The contract's independent joint-use declaration is an external assumption about validity on this path and compatibility with the frozen forecast; the program does not infer it from the observed currents.

```json
{"schema":"clotho.iv-current-error-contract.v1","owner":"held-1","protocol_id":"sweep","fixture_id":"fixture","clock_id":"bench","signal_unit":"A","grid":[{"branch":"up","bias_uv":-1},{"branch":"up","bias_uv":1},{"branch":"down","bias_uv":1},{"branch":"down","bias_uv":-1}],"qualified_at_tick":2,"valid_through_tick":9,"independently_qualified_joint_use_with_forecast":true,"support":{"kind":"coordinate_box","lower_a":[[-3,4],[-3,4],[-3,4],[-3,4]],"upper_a":[[3,4],[3,4],[3,4],[3,4]]}}
```

Copy owner, scope and actual grid from the frozen plan. The contract must have been qualified no earlier than design freeze and strictly before issue, and remain valid throughout the sweep. Before its first knot, an independent receipt must bind E *and* the exact canonical forecast bytes F:

```json
{"schema":"clotho.iv-conditioned-curve-error-publication.v1","forecast_sha256":"<sha256(F)>","error_contract_sha256":"<sha256(E)>","clock_id":"bench","available_tick":4,"independently_attested_before_sweep":true}
```

The subsequent held packet uses the original `clotho.iv-conditioned-curve-held.v1` shape, including the hash of **this** receipt. The available tick must be at or after issue and strictly before the first knot. Hashes bind contents, not physical chronology or metrology. Wrong scope/chronology, missing held knots or an unmatched achieved waveform cannot yield a score; bound-byte mismatches fail without publishing output.

Let C be the convex hull of admitted **whole** forecast trajectories for the achieved mode, and B the indicated readings plus the frozen error support. The result is the exact minimum of ||p−y||∞ over p∈C, y∈B. It returns one nearest p,y and the common forecast atom weights. If distance is positive, a signed normal u certifies the exact gap min_B u·y − max_C u·p with ||u||₁≤1; every possible true curve then lies outside C. At zero distance, `intersects:true` is existential only: *at least one* possible trajectory agrees. A Cartesian box is not enumerated corner by corner; the closed coordinate constraints enter one exact linear program.

**Synthetic threshold.** For the constant forecast family 1…3 A and indicated readings [1,2,2,5/2] A, a ±1/2 A instrument bound leaves a **1/4 A** gap. At ±3/4 A it just touches: the constant 7/4 A is a common witness. A larger bound remains compatible, not proof of accuracy. This example tests certificate logic; it says nothing about any particular instrument or physical device.

From `rust/`: `cargo test -p clotho-cli --test iv_ridge_curve_bridge_workflow held_conditioned_curve::meter` and `cargo test -p clotho-core --lib curve_distance::meter`.

## Correlated calibration or drift profiles

A common offset does not change a sweep's shape. For a signed meter calibration that couples all knots, preserve the *same* profile mixture for the entire true curve. Replace only the preregistered `support` in E (then rebind the pre-sweep receipt):

```json
{"kind":"profile_hull","profiles":[{"id":"low-offset","delta_a":[[-3,4],[-3,4],[-3,4],[-3,4]]},{"id":"high-offset","delta_a":[[3,4],[3,4],[3,4],[3,4]]}]}
```

The 1–16 named signed correction profiles describe **their entire closed convex hull**, not independently chosen per-knot limits or isolated discrete states. An intermediate mixture must be physically admissible for this contract. Each admissible correction profile must be usable jointly with the forecast family; if the forecast and meter reuse the same unknown nuisance in a constrained way, this contract is not justified.

The scorer returns the sharp minimum and maximum of distance from a possible true curve to the forecast family. `intersects` asks whether **some** corrected trajectory is admissible; `all_compatible` asks whether **every** allowed corrected trajectory is admissible (not whether every possible forecast is accurate). For the minimum, a linear program varies one simplex vector for forecast atoms and a second for correction profiles. Both are returned along with the nearest pair or a separating normal. For the maximum, distance to the convex forecast family is convex, so a worst point is attained at an input correction vertex. The report includes every named vertex's forecast witness or separator; ties choose the earliest supplied index. Scores are in amperes with no noise-distribution or coverage interpretation.

On the example above, the coordinatewise ±3/4 A box intersects while a **single common ±3/4 A offset** cannot fix the shape: the minimum discrepancy remains **3/4 A**. In contrast, two opposing alternating ±1 A profiles around constant 2 A each miss a constant-curve forecast by 1 A. Their equal mixture exactly matches: the best distance is 0 despite neither named endpoint intersecting. Constant ±1 A offsets about 2 A stay wholly inside the 1…3 A forecast segment, certifying both some and all. Signed cancellation, existential compatibility and universal compatibility are distinct.
