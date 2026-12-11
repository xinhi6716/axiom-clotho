# When the acquisition schedule changes the possible I–V curves

The [unconditional timing action](IV_RIDGE_WORK_CHARGE_MODES.md) assumes the **same entire current family is attainable on each schedule**. This action instead accepts a separate externally qualified joint family for each schedule. A long dwell may admit a different residual pattern than a short dwell even when the pre-sweep Ridge features agree.

```
clotho predict-iv-ridge-conditioned-work-charge --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --evidence EVIDENCE --issue ISSUE --out NEW.json
```

**Reproducible synthetic example.** A row-free Ridge fit gives four currents with center `I=g` on the grid [-1,+1,+1,-1] µV. Each sweep lasts four seconds. On A the positive dwell lasts one second. Its joint atoms are (gain 1, zero error) and (gain 2, +1 A error at all knots). On B the positive dwell lasts two seconds and its only atom has gain 1 and +1 A error at all knots. At **8 C**, the possible work is **2 µJ on A** (half of each A atom gives four 2 A currents) or **4 µJ on B**. Never 3 µJ. At **4 C**, allowing the A response `I=1` on B would predict 2 µJ, but no admitted schedule realizes that pair. The discrepancy is due to wrong scheduling/response dependence, not numerical integration error.

### Evidence contract

Fit and bind the bridge as in [the row-free forecast](IV_RIDGE_WORK_CHARGE.md). Use the existing plan's `timing_modes` field to freeze the precise complete timing alternatives, their unit, the target pair (joules, coulombs) and the registration tick. Omit `terminal_work` and the older unconditional **certificate** `timing_modes`. Add this field to the independent qualification:

```json
"conditioned_modes": {
  "evidence_sha256":"<SHA-256 of the exact EVIDENCE file>",
  "independently_qualified_common_bridge_clock":true,
  "independently_qualified_exhaustive_achieved_schedules":true,
  "independently_qualified_linear_voltage_and_current":true
}
```

The evidence schema is `clotho.iv-ridge-conditioned-modes-evidence.v1`. Its mandatory scope fields are `model_sha256, query_sha256, lift_sha256, owner, protocol_id, fixture_id, grid, scales_a, radius, support, calibration_owners, clock_id, tick_ns`. These must match the exact frozen inputs and ordered outer support/box. The `modes` array must follow the frozen list **in order**; for instance, one entry in the example is:

```json
{"id":"A","ticks":[5,6,7,9],"qualified_at_tick":2,"valid_through_tick":9,
 "independently_qualified_exact_joint_convex_support":true,
 "atoms":[
  {"gain_zero":[[1,1],[0,1]],"residual_a":[[0,1],[0,1],[0,1],[0,1]]},
  {"gain_zero":[[2,1],[0,1]],"residual_a":[[1,1],[1,1],[1,1],[1,1]]}
 ]}
```

An atom is a complete tuple `(g,z,e₁,…,eₖ)`, where the additive errors are in amperes. An independently justified **attainable** closed convex hull of the 1–16 declared tuples, not a collection of measurements, a marginal range, a coverage band, or a guessed combination rule, is required **per mode**. The convex coefficients apply jointly to all coordinates. Each atom must stay in the actual upstream gain/zero polygon and hard nodal error limits. The support declaration must be available by parent qualification, before issue, and valid through sweep end. The command checks bytes and consistency; it does not certify an external clock, assign probabilities, or infer convexity from a finite sample. Missing evidence does not justify silently dropping a mode or using the parent box for it.

After storing the evidence digest in the qualification, bind its digest to the plan and generate a fresh canonical `issue-iv-ridge-curve-plane`. The new action replays the fit/lift and verifies the exact issue bytes. It evaluates each atom on its own ordered clock using linear-segment integrals of V·I and I. Because these integrate linearly in nodal current on a fixed schedule, the exact projection is the per-mode hull of atom images. It never convexifies across clocks. Vertex and interior witnesses cite zero-based atom indices; interior weights (at most three) reconstruct one full fitted current trajectory. Distinct atoms with the same projection use the first index deterministically. Signed work is terminal work, not dissipated energy.

From `rust/`: `cargo test -p clotho-cli --test iv_ridge_curve_bridge_workflow conditioned_`; `cargo test -p clotho-core --lib conditioned_mode`. The examples use synthetic fits and delete the training and held files before prediction. No physical calibration or independent device result is asserted.
