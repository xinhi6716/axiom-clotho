# Conservative whole-owner calibration with partially observed I–V curves

`calibrate-iv-censored-owner-band --plan PLAN --input CAL --seal SEAL --out NEW`
uses **every preregistered physical calibration owner** to bound the complete-data
split-conformal rank. It does not replace the strict complete-case workflow. A
frozen, independently recorded plan binds the fitted model digest, disjoint
training/calibration roster, positive per-knot scales, ordered modes/repeats,
signed grid, one fixed center per mode/owner, and sweep starts, before any
calibration sweep. Reusing an owner, editing the plan after sealing, or
substituting an unregistered acquisition cannot yield a radius.

For each documented acquisition of a physically defined target, supply
`bounds_a` on the **true terminal current in amperes**. Endpoints are fractions
`[signed_i64, positive_i64]`. A singleton is an exact hard reading; a lower
saturation threshold or unknown value is `[[threshold,1],null]` or
`[null,null]`. Neither case is a measured zero. Null endpoints denote
unbounded knowledge, not an infinite physical value. Conventional noise
standard deviations and a current-compliance setting are not hard bounds.
Every registered mode/repeat/knot must have a provenance row. Use
`target_status:"physically_undefined"` if physical breakdown prevented a
scheduled target; no latent current is silently invented. Missing evidence that a
protocol was completed, or a defined target lacking a registered repeat ledger,
also blocks calibration. Files and booleans are caller-provided metrology
evidence; local digests alone do not authenticate an independent timestamp.

With center μ, scale s>0 and hard support I, each knot contributes
`distance(μ,I)/s` and `sup_{y∈I}|y−μ|/s`. The maxima across all modes, repeats
and knots give `L_i ≤ S_i ≤ U_i` for the unobserved complete owner score.
For k = ceil((N+1)(1−α)), the only issuing radius is the k-th *upper* endpoint
among the full N. Its split-conformal band contains the oracle complete-data
band, provided the latent owner vectors are exchangeable under the same fixed
policy and the hard bounds actually contain the targets. Missingness may depend
on current. The lower order statistic is diagnostic; arbitrary dependence
among physically possible completions may make the bounds conservative.
If k>N or k exceeds the count of finite U_i, issue no finite radius. This
is not a conditional-on-finite-issuance coverage claim. With N=19, α=.1,
k=18: one unbounded U_i is tolerable; two are not.

Synthetic demonstration:

```sh
clotho calibrate-iv-censored-owner-band \
  --plan examples/iv-censored-owner/plan.json \
  --input examples/iv-censored-owner/cal.json \
  --seal examples/iv-censored-owner/seal.json --out new-calibration.json
```

The fixture's nine owners yield lower radius 8 and conservative upper 9.
A 21-owner leave-one-out integration test (mode-A residual 0, mode-B residual i,
highest owner's mode B censored) gives 19/21 coverage for the upper rank
and for an oracle that saw all labels, versus 18/21 when dropping the
incompletely measured owner. These are synthetic checks, not measured gains.
