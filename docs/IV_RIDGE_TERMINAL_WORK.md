# Signed terminal work of a frozen Ridge I–V family

`predict-iv-ridge-terminal-work` answers one conditional question before a sweep: what signed terminal work in joules is possible for the **same** lifted and issued complete curve when the achieved path matches the registered acquisition schedule? It does not accept observations, fitted planes, a duration, an interpolation override, or endpoint currents on the command line.

```
clotho predict-iv-ridge-terminal-work --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json
```

Use the inputs to `issue-iv-ridge-curve-plane` and the immutable bytes it actually issued. Before issuing, register the following optional object under `terminal_work` in the plan (example only):

```json
{"clock_id":"synthetic-clock","tick_ns":[10,1],"ticks":[5,6,7,9]}
```

In the independent qualification packet, add `terminal_work` with the identical schedule and its three distinct supporting declarations:

```json
{"schedule":{"clock_id":"synthetic-clock","tick_ns":[10,1],"ticks":[5,6,7,9]},
 "independently_qualified_linear_voltage_and_current":true,
 "independently_qualified_achieved_schedule":true,
 "independently_qualified_joint_residual_box":true}
```

The plan's `sweep_start_tick` and `sweep_end_tick` must equal the first and last acquisition ticks (5 and 9 above). The base certificate must cover all ticks. One tick per issued ordered knot, strictly increasing, including any branch-transition/dwell segment. The clock identifier and its positive rational nanosecond scale must match literally in both files. An acquisition schedule is not inferred from the number of points, a nominal scan speed, or instrument commands. A different achieved schedule does not inherit this prediction.

The certification means voltage and current are separately linear on each segment, the prescribed terminal trajectory/timebase is qualified for this route, and every residual in the issued simultaneous Cartesian box is jointly admissible for each support point. Pointwise coverage intervals alone do not satisfy this contract. This CLI checks declarations, digests and native reconstruction; it cannot certify hardware metrology.

For each segment of duration `dt`, the two exact endpoint-current weights are `dt(2V0+V1)/6` and `dt(V0+2V1)/6`. Integration uses ordered signed microvolt biases, the registered tick-to-second conversion, and ampere-valued heads. Currents use **one** common gain and zero across the complete curve. Extreme work is attained by a hull vertex and the residual signs matching these weights. The output carries both attaining current vectors, the exact signed work interval, an independently varying knot relaxation, and digests of the inputs. The model's signed continued fractions are never reduced to fixed-size integer pairs or rounded binary64 envelopes.

Missing timing or residual evidence yields HOLD with null result; different schedule bytes after issue cannot silently alter a receipt. This is not loop area, absolute energy consumption, calorimetry, probability of coverage, or validation on a measured device. The integration and counterexamples in the Rust tests are synthetic.

A separate `qualification.hard_residual_box` must identify the identical
model SHA-256, ordered `scales_a` and exact `radius`, with
`independently_qualified_hard_joint_box` true. The schedule's residual flag
alone cannot certify a modified current box. A conflicting bound prevents a
fresh issue; a missing/unqualified box withholds work, even if the general
curve issue was allowed.
