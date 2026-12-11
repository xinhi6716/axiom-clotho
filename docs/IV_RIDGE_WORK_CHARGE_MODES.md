# Which clock modes can realize a specified (work, charge) pair?

`predict-iv-ridge-work-charge-modes --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json`
projects a **fitted** row-free signed I–V Ridge forecast under each independently
supported complete timing schedule. It accepts neither target observations nor
replacement plane coefficients. Work is signed terminal joules, not dissipation;
charge is signed coulombs. The program reports the attainable mode IDs and, for
each, a single consistent gain/zero, full ampere-valued currents and at most
three convex vertex weights reconstructing the pair. It never interpolates
between two timing schedules or treats them as equally probable.

Use the same fit, lift, protected-owner and [hard-box
contract](IV_RIDGE_WORK_CHARGE.md) as the single-clock action. Instead of the
single-clock `terminal_work` field, add this to the bridge plan:

```json
"timing_modes": {
  "registered_tick": 1,
  "time_support": {
    "clock_id": "bench", "tick_ns": [1000000000,1],
    "schedules": [{"id":"A","ticks":[5,6,7,9]},{"id":"B","ticks":[5,6,8,9]}]
  },
  "target_j_c": [[9,4000000],[6,1]]
}
```

The 1–8 schedules must be distinct, strictly increasing, on every ordered knot
(4–16), from the exact frozen sweep start through its end. Registration must be
within the design window before issue. In `qualification.timing_modes`, copy
`model_sha256,query_sha256,lift_sha256,owner,scales_a,radius` from the plan,
`support` from the independent calibration, and the whole ordered `time_support`
above. The external certifier must explicitly attest
`independently_qualified_common_bridge_clock`,
`independently_qualified_exhaustive_achieved_schedules`,
`independently_qualified_linear_voltage_and_current`, and
`independently_qualified_full_curve_family_for_each_schedule`.
Bind the qualification bytes to the plan, then issue the canonical
`issue-iv-ridge-curve-plane` before using this command. The plan separately
freezes the target; an updated target requires a new issue, not post-issue
selection. A digest does not independently establish the physical assumptions.

The last declaration means **each** listed schedule admits the entire issued
gain/zero × hard residual family; merely observing the scheduling and curve
marginals is insufficient. Correlation of dwell history with device or fixture
state can invalidate this product even if each observed elapsed pattern is real.
Unknown clock, nonexhaustive support, a statistical-only residual box, or absent
evidence about this conditional family does not produce a numeric region.
Mismatched known clock, stale certificate/issue, duplicate or partial schedules
are rejected. For each valid timing mode, affine integration uses voltage and
current separately linear in achieved time on each segment. Round-off or
downcasting of the fitted rational coefficients is not required.

**Synthetic replay.** A four-owner Ridge fit gives the same current `I=g` at
all four knots of the signed grid [-1,+1,+1,-1] µV, with g in [1,2] A and
zero residual error. Both schedules take four seconds; the middle positive
dwell lasts one second in A and two in B. At charge 6 C both modes require
g=1.5 A, so the only possible work values are 1.5 µJ and 3 µJ. The midpoint
2.25 µJ would be inside a global convex hull; **no** mode can realize it.
Run `cargo test -p clotho-cli --test iv_ridge_curve_bridge_workflow timing_modes`
from `rust/` for this fitted example, a >128-bit lifted current, and strict
evidence/clock failure cases. These are synthetic, not measured-device results.
