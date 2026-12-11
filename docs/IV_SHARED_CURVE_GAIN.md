# Calibrated signed I–V curves with one common gain

Given pre-sweep predictions `base_a[j]` and signed `reference_a[j]`, issue

    y[j] = base_a[j] + s * reference_a[j] + e[j]
    L <= s <= U; |e[j]| <= q for ALL registered j, with ONE s per owner curve.

The positive gain interval is externally calibrated and frozen. It is not
estimated from the held curve. Each calibration or issued forecast may also
supply an optional `forecast.gain_band` from already-available standards.
That closed interval must be a positive subset of the protocol band and applies
to the whole owner curve; explicit null, reversed or outside support is rejected.
The same frozen rule for obtaining it must apply to all owners. With the field
omitted, the global band applies. The complete-curve loss is in amperes. Both
signed voltage polarities and at least one increasing and one decreasing
contiguous branch are required. The same bias on different branches remains
two different coordinates. No between-knot interpolation, new-process claim,
causal link or hardware result follows.

### Synthetic example (not a device result)

From the repository root, with a built native `clotho` on PATH and fresh output
paths:

```sh
D=examples/iv_shared_curve_gain
clotho fit-iv-shared-curve-gain --input "$D/fit.json" --out art.json
clotho issue-iv-shared-curve-gain --artifact art.json --input "$D/query.json" --out issue.json
# Register this hash in an independent log BEFORE revealing the observation.
H=$(sha256sum issue.json | cut -d' ' -f1)
jq --arg h "$H" '.issue_sha256=$h' "$D/held-template.json" > held.json
clotho score-iv-shared-curve-gain --artifact art.json --issue issue.json --input held.json --out report.json
```

The three calibration owners' different gains all lie in [3/4,1]; their
whole-curve scores are zero, so rank 2 gives q=0. The held reference is
[-4,+4,+4,-4] µA. Every coordinate of the synthetic held vector
[-3,+4,+3,-4] µA lies within its individual projection. The first knot needs
gain 3/4 and the second needs 1. No single gain works: the true joint distance
is 0.5 µA at gain 7/8, `gain_witness_cf` at the issued radius is null, and
`separate_compatible=true` is not a successful forecast.

### Exact score and calibration

Set t_j = y_j − b_j and a_j = reference_j. For a proposed radius r, each
nonzero a_j permits an interval of gain values with center t_j/a_j and
half-width r/|a_j|. The physical interval [L,U] and all such intervals have
a common point exactly when all pairs intersect. Hence the minimal r is the
largest of:

* the single-knot distances from t_j to the interval with endpoints L*a_j
  and U*a_j (also handles a zero coefficient and a fixed prior);
* |t_i*a_j − t_j*a_i| / (|a_i| + |a_j|) for distinct nonzero loadings.

Intersecting the inverse strips at that minimum returns the **complete**
closed interval of minimizing gains. At the issued radius it returns all
gains jointly compatible with the observation, or null. `projection_a_cf`
alone is the Cartesian relaxation, not the joint set.

All gain endpoints and currents are signed integer pairs [n,d], d>0. Emitted
exact scalars are [is_negative, continued_fraction_terms], with unsigned
continued-fraction coefficients written as **binary strings**. Inputs and
clock fields are checked strictly; coverage = [p,d] represents desired
coverage, not alpha. There are 4–64 positional knots on one frozen grid and
up to 256 distinct owners per role. One input file is at most 1 MiB. Each
calibration or held owner supplies exactly one preregistered complete curve;
replicates are not additional owners. To use an owner-level repeat aggregate
one must specify that construction in the external protocol before measurement.
Ordered vectors always refer to the exact registered grid; they do not
verify that an upstream instrument has labeled data correctly.

The row-free artifact records the design and disjoint owner rosters (a model
with no training owners may declare an empty training roster), plus rank
k=ceil((G+1)*p/d) and the kth calibration-owner joint score. If k>G there
is no finite issued cutoff and the held result is a HOLD, not a miss/pass.
`fit` requires every registered calibration owner exactly once and all
observations before artifact availability. `issue` accepts one prelisted held
owner, with no observation field, and requires artifact availability before
issue and issue before the sweep. The score command checks the actual issue
bytes against the held digest, replays the label-free issuance using the
original artifact, and then checks held owner, grid and observation time.

The program cannot certify clocks, true physical identity, preregistration,
the origin of the base/reference values or exchangeability. Hashes detect
changes relative to a trusted pre-sweep log; they do not authenticate history.
Conformal coverage requires exchangeable independent **whole owners** with the
same design/selection rule. The guarantee is marginal for a new owner, not
conditional on its process or a guarantee that the individual's physical
gain will be identified. A change in the signed reference shape not expressible
through one allowed gain can still produce a miss.
