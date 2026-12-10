# A five-point rank-one match can still exclude every decaying pole

Given five equally spaced **attained point samples**, can a single corrected trace in the declared error box be explained by an independently justified affine background plus one real decaying mode? `audit-iv-sparse-decaying-pole` answers that question exactly when at most one raw reading has a nonpoint uncertainty interval. It distinguishes a compatible nonzero decay, a purely affine trace, and exclusion of the entire family. This is a retrospective check of one packet, not the prediction of a sixth sample.

## Try the determinant false positive

From a repository checkout with the CLI built:

```sh
clotho audit-iv-sparse-decaying-pole \
  --input examples/sparse-decaying-pole/negative-rate-only.json --out result.json
```

In the synthetic example the true five readings are `(-2,0,q,-1,-2)`. The report for the middle reading is zero. A signed **report minus truth** error interval `[1/2,2]` puts its true value in `[-2,-1/2]`. The determinant does vanish for one such value. But its only possible exponential rate is negative. The output is `decaying_pole_and_affine_excluded`, with `hankel_zero_possible=true`. This closes a failure case in the [necessary determinant diagnostic](iv_five_point_hankel.md), without inventing point estimates.

Change just that error interval to `[[0,1],[1,1]]`. The new true interval is `[-1,0]` and the result becomes `nonaffine_decaying_pole_compatible`. The two determinant roots are `q=-1±√6/3`; their corresponding per-step ratios are `r=(-1±√6)/5`. Only the plus solution is a positive decay in the declared band `[1/8,3/4]`. The CLI certifies its existence exactly without rounding either root to a rational candidate.

## Why the test is sufficient, not just necessary

On the attained grid, write `y[k]=B+C*k+A*r^k`, for one common per-step ratio `0<r<1`. There is no amplitude-sign, slope or offset restriction. Let `a,b,c` be the three consecutive second differences. An exact trace from this model satisfies `b=r*a` and `c=r*b`. If `a=b=c=0` the trace is affine, with zero amplitude; any registered rate fits and no rate is identified. If `a=0` but either other difference is nonzero, no member fits, even if the determinant vanishes.

For `a≠0`, test **both** `D=a*c-b²=0` and `L≤b/a≤H` for the same corrected reading and independently provided positive band `[L,H]`. These conditions are sufficient: set `r=b/a`, `A=a/(1-r)²`, `B=y[0]-A`, and `C=y[1]-y[0]-A*(r-1)`. The model matches the first two readings and all three second differences, hence all five readings.

With the sole varying true reading `q`, each of `a,b,c` is affine in `q`, and `D(q)` has degree at most two. For each sign `s∈{-1,1}`, intersect the original closed interval with the rational half-lines

- `s*a(q)>0` (strict; do not divide at zero),
- `s*(b(q)-L*a(q))≥0`,
- `s*(H*a(q)-b(q))≥0`.

On the resulting interval, evaluate the quadratic at its endpoints and any interior stationary point. These points separate monotone segments: opposite signs isolate exactly one interior root; a zero endpoint counts only if included. A linear root is computed rationally. An identically zero polynomial accepts its entire clipped domain. The separate affine check solves all three linear equalities on the same true interval. Thus a partially open domain, an exact rate boundary, a tangent root or a non-rational root receives the correct decision. The method never widens the three shared differences independently.

## Packet and certificate

The example is a complete input. A fraction is `[i64 numerator, positive i64 denominator]`; there are no floating-point tolerances. Each of the five (possibly asymmetric or biased) signed bounds is converted to `[report−upper,report−lower]`; both endpoints are included. Multiple singleton *nonzero* biases are allowed. The time fields must be exact, strictly increasing and equally spaced. A commanded dwell, integration window or nominal sample index is not a qualified point clock. A rate is dimensionless **per attained step**, not inverse seconds; require `0<L≤H<1`, with a singleton band allowed. A false qualification or a missing input can return `hold_*`; malformed active fractions, inverted bands and unknown fields are errors. Two or more varying raw coordinates return HOLD, not a relaxed verdict.

In a scored certificate, `coordinate_index` is zero-based (0 by convention for an all-point packet); `varying_read_index` is null in the all-point case. `determinant_polynomial_c0_c1_c2_cf` gives the coefficients in powers of that **true reading**, not the reported reading or its error. Each nonaffine component includes a curvature sign and is either a single exact rational point, a unique root of that polynomial strictly between the listed endpoints, or the entire stated interval. An isolating interval is **not** a continuum of witnesses. For any actual root, substitute it back into `b/a` for the corresponding rate. `affine_coordinate_cf` is null unless all second differences can be zero. Exact rational outputs use `[negative,[a0,a1,...]]`, the simple continued fraction of the absolute value, with partial quotients encoded as binary strings. HOLD has a null certificate; no output file is overwritten.

## Source and limits

The standard link between exponential sequences, polynomial roots and shifted Hankel recurrences is described by Potts and Tasche, [*Parameter estimation for nonincreasing exponential sums by Prony-like methods*](https://www-user.tu-chemnitz.de/~potts/paper/LAA_Prony.pdf), §1, eqs. (1.2)–(1.5), and Remark 2.5. The clipped sparse-hard-box proof and counterexample above are derived here, not reported results from that paper. A compatible decay need not come from the fixture: the test does not separate device and instrumentation, infer the latent-affine assumption, count mechanisms, or establish accuracy on a measured device. Exclusion applies only to the supplied box, rate band and qualified model.
