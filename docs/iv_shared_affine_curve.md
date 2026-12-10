# Predict one registered I–V knot vector with a shared affine calibration

`predict-iv-shared-affine-curve` predicts device current **before** any target device-current receipt is available. Supply the measured boxes at 3–24 distinct prior voltages, an independently calibrated strictly positive gain interval and signed offset interval, and a frozen ordered list of 2–2048 future knots. The same gain **and** offset must fit every prior row and remain fixed over every target branch. Output is a sharp closed interval at each registered knot and **one realizable complete knot vector**, not a continuous interpolant. This is a deterministic set forecast, not a learned predictor or a confidence interval.

```sh
cargo run --manifest-path rust/Cargo.toml --locked -p clotho-cli -- \
  predict-iv-shared-affine-curve \
  --input examples/iv-shared-affine-curve/query.json --out curve.new.json
```

## Read the synthetic example

Every prior has the exact values device current D=1, reference R=1 and latent contribution L=0. Thus D=L+gR+b forces **b=1−g** and the prior calibration allows 1≤g≤2. Three time-ordered knots use R=(2,3,0), L=0. The first and third visit the same voltage on different branches.

| Knot | Branch, voltage | Formula for device current | Sharp interval |
|---|---|---|---|
| k1 | out, 1 | 1+g | [2,3] |
| k2 | out, 2 | 1+2g | [3,5] |
| k3 | back, 1 | 1−g | [−1,0] |

The all-lower-endpoints vector (2,3,−1) is **impossible**: the first coordinate requires g=1 and the third requires g=2. The reported common witness g=3/2, b=−1/2 gives the possible vector **(5/2,4,−1/2)**. Other curves are possible, and this witness is neither an expected curve nor necessarily the midpoint of the marginal intervals.

## Input and clocks

* Use `clotho.iv-shared-affine-curve-query.v1`. The five explicit qualification gates and prior `rows` follow the [single-target hard-box contract](iv_affine_gain_target.md). A band is a pair of closed signed rational endpoints, each `[i64 numerator, positive i64 denominator]`. All D, L, gR and b use compatible current units.
* A knot has exactly `id, branch, voltage, available_tick, target_tick, reference, latent`. No held D, status, future measured reference or label is input. Future reference/latent **bounds**, not outcomes, must be available before issue. A prospective measured-current validation is a separate operation.
* All ticks are from one prequalified monotonic time base. For every prior: `calibration_ready_tick < acquired_tick <= received_tick < issue_tick`. For every target: `available_tick < issue_tick < target_tick`. Target ticks must increase in the supplied order. No sorting, knot deletion or interpolation. Branch labels distinguish visits; a voltage can appear on different branches but not twice on the same branch. Prior voltages cannot be reused as targets, even under an equivalent unreduced fraction.
* IDs are unique across priors and targets, 1–64 ASCII letters, digits, dot, dash or underscore; branch labels use the same syntax, not the same uniqueness rule. A later replay may use the output's SHA-256 of the **exact query bytes** for binding. A hash is not proof of when the specification was frozen.
* `same_transfer_qualified`: one invariant affine calibration; `joint_hard_boxes_qualified`: the *joint* admissible domain is the Cartesian collection of the supplied row/knot boxes, conditional on g,b and the stated row equations. Unknown cross-knot drift, hidden repeated-reference equality, common latent variation, command-vs-achieved mismatch, stochastic ranges, compliance or censoring can invalidate this interpretation. Do not silently substitute marginal error bars. `independent_calibration_qualified`, `target_bounds_prespecified`, and `matched_voltages_qualified` attest the calibration source, availability of matched knot boxes and voltage mapping. The program does not authenticate these declarations. The frozen input is limited to 1 MiB.
* `hold` or `incompatible` returns no knot values and no common witness. A false qualification, a missing active packet, insufficient priors or ineligible timing yields HOLD. An empty common calibration is incompatible. An active malformed or aliased roster, nonpositive gain, reversed band or unexpected field (including held device current) is an input error. Use a new output path.

## Why each endpoint is sharp

For a given g>0, occurrence of each prior D box is equivalent to

```text
Dlo − Lhi − g Rhi ≤ b ≤ Dhi − Llo − g Rlo.
```

Intersect all lower and upper affine bounds and the original calibration box; the result P is one closed, bounded convex feasible polygon (possibly a segment or point). Restricting g requires every lower line to lie below every upper line at the **same** g. Retain the two gain extremes and active line crossings on each boundary once, then reuse those vertices for the entire list. At knot j minimize `Llo_j + g Rlo_j + b` on its lower boundary and maximize `Lhi_j + g Rhi_j + b` on its upper boundary. Positivity of g selects the correct R endpoint even for negative reference currents. Linear objectives on each segment attain their extremes at a vertex. Connectedness and continuity fill the full interval between extrema.

Each lower/upper `endpoint_witnesses` entry carries its own g,b,R,L. Its g,b satisfies **all** prior rows and can be completed at all other future knots, but endpoint witnesses must not be mixed between knots. `range_semantics` states this distinction explicitly. The separately reported `common_witness` interpolates between two feasible calibration vertices, chooses one feasible completion of every prior row, and applies exactly that shared pair to each knot's R,L midpoints; all D values can thus be verified by substitution. All reported currents/calibrations use `[is_negative,[binary_simple_continued_fraction_coefficients...]]` like the scalar command, without conversion to binary64.

The synthetic example and checks (including a 1200-knot registration) validate the accounting. They do not establish measured device/process transfer, actual future coverage or improved prediction error.
