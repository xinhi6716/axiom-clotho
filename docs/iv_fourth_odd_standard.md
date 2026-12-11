# Which fourth signed standard can expose odd curvature?

After three attained standards at normalized levels `−1, 0, +1`, every set of three readings fits a quadratic, even with zero noise. A cubic term can hide in `d(x³−x)`: it vanishes at all three standards but not at an interior operating point. This planner chooses **one** additional read from a predeclared equal-cost menu. It uses hard error budgets and the registered levels, not any measured DUT or standard outcomes.

```sh
clotho plan-iv-fourth-odd-standard \
  --input examples/iv-fourth-odd-standard/design.json --out plan.json
```

**What changes in the example:** independent errors at all four reads are bounded by 1 µA. For a cubic coefficient of magnitude 12 µA, a fourth standard at ±1/2 can give exactly the same four readings as a quadratic; at ±3/5 the same coefficient is guaranteed distinguishable. Both levels cost one read. At ±3/5 the sharp blindness threshold is 35/3 µA, versus 12 µA at ±1/2 and 992/15 µA at +1/16. An apparently noiseless read on a different channel is excluded, not ranked first. These are synthetic fixture designs, not measured corrections or predictions of switching.

## Model, sharp loss and witness

Let `x = signed physical standard / reference_half_span`, and let the common response be any degree-at-most-three polynomial `a + bx + cx² + dx³` on [−1,1]. A node’s response is in `response_unit`; the coefficient d has that same unit because x is dimensionless. With nodes `u = [−1,0,1,t]` and hard error half-widths `e_i`, form

    w_i = 1 / product_{j != i} (u_i - u_j)
    estimated d = sum_i w_i y_i
    radius R = sum_i |w_i| e_i

The weights are the cubic coefficients of the four Lagrange basis functions: they annihilate constants, linear terms and quadratic terms exactly. Each admissible error shifts the estimate by at most R, and the signed box corner attains R. Thus R is the minimax point-estimation error, **not** the threshold for guaranteed discrimination. The set of possible coefficients for a given report has diameter **2R**. If `|d| > 2R` no quadratic can produce the same data; at equality it can. Quadratic q=0 and a cubic taking values `2 sign(w_i)e_i` at the four nodes share the report `sign(w_i)e_i`. The output includes this packet and the second world’s actual polynomial; scaling or flipping their signs realizes every blind magnitude in between. If a positive derivative without a fixed slope bound is desired, adding the same sufficiently steep linear trend to both worlds leaves the contrast unchanged; additional slope constraints are not modeled here.

At a registered operating level s, the blind **odd component relative to a cubic’s own noiseless three-anchor quadratic** has sharp magnitude `2R |s³−s|`. This is not the total difference between arbitrary admissible responses and is not an uncertainty interval for a measured device. At the anchors the odd component is structurally zero. Noise-free distinct nodes give R=0. For equal nonzero radii e the normalized loss for t>0 is `R/e = (2−t)/(t(1−t))`: the continuous optimum is at `2−sqrt(2)`, not at 0 or the endpoint. The command compares only actually offered rational levels; all exact ties are returned.

## Input and output boundary

- `anchor_half_errors` and `anchor_ticks` are ordered **left, center, right**, not necessarily in time order. Each anchor must already have been attained on the registered path at a distinct tick within validity and strictly before the decision. Half-errors are symmetric **hard** bounds, not standard deviations. The future measurement is counted once at its own candidate-specific hard error. All four errors must admit the whole Cartesian box.
- Each normalized candidate `level` is nonzero and strictly within (−1,1). Cost must match exactly; route, reachable level and future validity are checked before comparison. No candidate is provisionally selected from a mismatched path, an expired time, an unattainable setting or a different budget. If none qualifies, there is no numerical recommendation. The decision is prospective and does not certify that the planned read actually happened.
- The model class, three anchor attainments, unchanged path and Cartesian error qualification come from independent evidence; the booleans do not verify them. A quartic proportional to `(x+1)x(x−1)(x−t)` remains completely invisible to four noiseless readings. There is no claim on arbitrary transfer functions, unknown path drift, or intervals learned from training residuals.
- Rational inputs use signed 64-bit numerator and positive denominator pairs. Output fields ending in `_cf` use Clotho's exact rational encoding `[negative, [binary continued-fraction terms]]`. Infer a ranking from the numerics, not lexicographic term order. `optimal_ids` preserves menu order among equal minima. No float comparison or near-zero tolerance is used.
