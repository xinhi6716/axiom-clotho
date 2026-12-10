# After the first report: buy the right second read

**Synthetic, offline set-membership design.** Both fixed schedules in this example leave a worst target width of **1**. Waiting to see the same first report before choosing the second reduces that maximum to **3/4**, with the same two acquisition slots, probe cost and target. This is a guarantee for the registered bounded model, not a measured improvement on RRAM, an expected risk, or an instrument controller.

## Replay

From this directory, with the native `clotho` executable in PATH:

```sh
clotho plan-iv-adaptive-second-read --input synthetic-triangle.json --out plan.json
clotho choose-iv-adaptive-second-read --input synthetic-triangle.json --first synthetic-first.json --out choice.json
clotho apply-iv-adaptive-second-read --input synthetic-triangle.json --first synthetic-first.json --choice choice.json --second synthetic-second.json --out target.json
```

Use new output filenames. All three examples use a single synthetic case. The first receipt reports `1/2`; the choice is `minus`; the attained second report is `-1`. The resulting target band is **[1, 3/2]**. Another second report can give a narrower interval or contradict the model. The planner neither reads a target label nor pretends a prospective worst case was measured.

## Frozen model and qualification

* Input fractions are `[integer,positive_denominator]`; bands are ordered pairs of fractions. Output exact CF values are `[negative, binary_partial_quotients]`, interpreted as a finite simple continued fraction of the absolute value. No floating point or grid is used.
* One calibration pair `(g,b)` is shared by the entire case, `g>0`. Up to six earlier independent hard rows have `device = latent + g*reference + b`. Their closed intervals admit a convex polygon inside the positive-gain/offset prior; it may also be a segment or point. This is not a population training set.
* Up to twelve signed-weight target knots have **point** reference and latent. The target is their frozen weighted sum `T(g,b)`. The first signal has a registered independent signed error band. Each second option has an exact point reference, latent and **known point error** (possibly nonzero): an unknown-width second error is rejected. The empty-error case means two indistinguishable worlds must have the same second signal, not the same underlying gain.
* Register 1–8 candidate actions and the full tie-breaking order in advance. Positive first cost is common; every registered second must have the same positive cost. A second probe's `attainable` must cover its *sequence after the first* for every admitted first observation; a per-device or report-dependent feasibility test would require a different model. Qualification of the route includes a shared unchanged calibration and target across allowed probe routes/times, no perturbation, clipping, conditioning-based dropout or unmodeled shared drift. `target_preregistered` includes loadings, signs and weights. IDs are distinct; probes cannot reuse prior/target knot voltages. Repeated probe voltages are possible as separate events.
* Earlier rows require `registered < acquired < received < issue`. Future acquired/available times are planned in strictly increasing order before the target. Unattainable or late second actions are excluded and reported if a menu remains. No timely first or no eligible second means HOLD, not a made-up alternative. An unattested input is never upgraded by a favorable numeric range.
* `choose` reads the plan and **only the first receipt**. A qualified, matching case/plan SHA-256, event ID/voltage, exact registered acquisition/receipt ticks, and a dispatch tick strictly between first receipt and selected second acquisition are required. The earliest roster member among all exact ties wins. Unsupported, absent, unqualified or late first signals produce no choice. It never silently substitutes a different action.
* `apply` byte-replays the canonical choice from the first receipt, checks its digest against the independent second receipt, verifies case, action, voltage and dispatch, matches the preset times, and requires `second receipt < forecast issue < target`. It intersects both actual report strips with the *same* original polygon. Endpoint worlds contain gain, offset, knot values, summary and both errors. Missing, contradictory or late evidence produces no conditioned interval. Byte digests prove identity only; an external registration/receipt authority must actually attest temporal order and physical conditions. None of these commands triggers an acquisition.
* Qualification flags and `received_tick` assert provenance supplied by the caller: this implementation is not a trusted clock or a measurement authority. No policy with unknown precision, off-plan probes, new timing or report-dependent target changes is authorized by this example.

## Why the adaptive score is exact

For a fixed second read `j` with reference `r_j`, two candidate worlds share the same second report precisely when they can be written, in increasing gain order, as `p` and `p + u(1,-r_j)`, `u≥0`. Call that direction `v`, the first reference `r_f` and `d=r_f-r_j`. Any defining inequality `A·p+c≥0` for the original polygon must hold in both worlds, equivalent to `A·p+c+u min(0,A·v)≥0`. Common first errors require `|d|u≤e_hi-e_lo`. This is a bounded polytope in `(g,b,u)`: the registered gain box bounds both worlds and hence bounds `u`.

At each feasible point, attainable shared first reports fill
`[f(p)+e_lo+max(0,d)u, f(p)+e_hi+min(0,d)u]`, with `f(p)=r_f g+b+latent_f`. Target distance is `u |∇T·v|`. Projecting both first-report endpoints at every feasible triple-plane vertex and taking the upper convex-hull graph yields **all** conditional worst widths `W_j(y)`, including vertical and singleton support. Both interval endpoints are affine in the polytope variables, so their convex hull covers the whole lifted set; extrema are attained, not limits. There is no assumption that a projected extreme point itself appears in the original two-dimensional polygon.

The fixed comparator is `min_j max_y W_j(y)`; the registered policy achieves `max_y min_j W_j(y)`. Upper-graph vertices **alone** need not contain the adaptive maximum: the solver adds every exact interior intersection between action graphs, proving that all widths have fixed affine order on each remaining open cell. It evaluates the action at every closed knot separately, preserving all ties (including endpoint-only ties). At a worst first report it reconstructs a valid two-world certificate for **each** candidate; the adversarial pair can depend on the chosen read, but within each pair both reports are identical. The possible first-report support is common to all actions because any single world can be paired with itself.

### Triangle and controls

The earlier `+1`/ `-1` calibration rows yield `1≤g≤2, |b|≤2-g`. The first report is `y=b+e`, `e∈[-1/2,1/2]`; either second report is `b±g`, and the target is `g` (a difference of two specified future knots). For `-g`, the conditional width is `y+3/2` up to `y=-1/2` and `(3/2-y)/2` thereafter. The other graph is its reflection. Select `+g` at negative first reports and `-g` at positive reports; all actions tie at zero and both extreme endpoints. The **interior crossing at zero** attains the adaptive maximum; both fixed maxima occur elsewhere.

The executable tests also freeze a rectangular prior (1 = 1), noiseless first read (0 = 0), narrower triangular first error ±1/4 (1/2 = 1/2), and truncated triangle heights 7/10 (7/10 = 7/10) and 9/10 (9/10 → 3/4). These are constrained controls, not claims that another read or adaptivity always helps.
