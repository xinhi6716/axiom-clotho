# Ragged four-point, fixed-pole fixture audit

**Question.** Can four acquired point readings on one run be produced by an affine drift,
one independently known decaying fixture rate, and a single smooth remainder with a
specified hard curvature cap? The amplitude, offset and slope are unrestricted. No
unobserved point is filled in. The normalized contrast is in the original signal units.

Run the synthetic example from the repository root with a fresh output filename:

```sh
cargo run --manifest-path rust/Cargo.toml --locked -p clotho-cli --bin clotho -- \
  audit-iv-ragged-one-pole --input examples/ragged-one-pole/strict-gap.json --out ragged-new.json
```

## Contract

Choose one signal unit for all four reports; use that unit/s² for the cap. Set:

- `same_path_qualified`: same undisturbed trajectory, same output and fixture state.
- `grid_and_rate_qualified`: these actual **point** observations were made on the given
  clock, without rounding or retiming; the ratio per base step is fixed independently
  of the four reported values. A timestamp on a nontrivial acquisition window is not
  a point. Reset paths, boxcars, or an uncertain or fitted rate do not qualify.
- `hard_bounds_qualified`: the curvature limit is justified over the whole elapsed
  time (including missing samples); the four closed signed error boxes are jointly
  permitted in every Cartesian combination. Error means **report minus signal**,
  not an unknown standard deviation or a per-read confidence interval.

Ticks are strictly increasing u32 integers; the first need not be zero. All other
numbers are exact `[i64 numerator, positive i64 denominator]` (not JSON decimals).
Require h>0, 0<r<1, M≥0 and lower≤upper for each error. The implementation supports
a total tick span ≤64 and span × bit-length(reduced pole denominator) ≤256.
These are explicit computation limits, not physical exclusions.
The three qualification flags and version are required. An unqualified packet emits
`hold_unqualified`; incomplete qualified data emit `hold_missing_inputs` when a
top-level numeric field is absent/null. Both carry a null certificate. Malformed active
values or an unsupported design are input errors, not fixture exclusions.

## Why this support is exact

For k₀<k₁<k₂<k₃ define tᵢ=h(kᵢ−k₀), pᵢ=r^(kᵢ−k₀); the point model is

    yᵢ = a + b tᵢ + A pᵢ + f(tᵢ) + eᵢ,
    f ∈ C², |f''(t)| ≤ M, eᵢ ∈ [ℓᵢ,uᵢ].

Signed cofactors of the four-by-three matrix with rows (1,kᵢ−k₀,pᵢ) give the unique
annihilator c normalized to c₃=1. Each ordered triple determinant is positive by
strict convexity of the exponential. Thus c has signs (−,+,−,+). Pole amplitude
and both affine terms cancel exactly, even on unequal gaps. For S=Σcᵢyᵢ, preserve
the sign of every cᵢ when projecting the four signed error intervals onto [E₋,E₊].

Let K(s)=Σcᵢ max(tᵢ−s,0). The curvature contribution is ∫K f''; K vanishes at
t₀ and t₃, is negative at t₁ and positive at t₂. Integrating |K| as a piecewise-linear
function gives radius R=M∫|K|. Set u=−c₀(t₁−t₀)>0, v=t₃−t₂>0. The unique interior
zero is t₁+(t₂−t₁)u/(u+v). For M>0 the allowed raw contrast interval is strictly open:

    E₋−R < S < E₊+R.

Attaining the nonzero extreme would require a discontinuous sign flip of f''; smooth
transitions approximate it arbitrarily closely. Scaling such transitions attains every
interior value. At M=0 both endpoints are included. The error projection is closed
and sharp on the declared Cartesian product. Passing this scalar test is sufficient
for this four-point model: after choosing the curvature function and errors for the
observed contrast, the residual vector lies in the three-dimensional column space of
the nuisance matrix. It does not prove the nuisance law generated the data.

**Comparator.** Write Dᵢ for the difference of slopes across the two consecutive
intervals starting at tᵢ. The normalized contrast is v D₁−u D₀. Replace the common
f'' by an independent curvature choice in each adjacent three-point contrast while
keeping the same four readings, signed error projection and fixed pole. This closed
relaxation has radius M[v(t₃−t₁)+u(t₂−t₀)]/2. Its separate admissibility can miss
a contradiction on the overlapping time span. `independent_compatible` evaluates
the very same observed contrast on this relaxed bound, not a second dataset.

## Worked counterexample and interpretation

For [0,1,3,4] s, r=1/2, M=1, no report errors, c=(−2/5,11/10,−17/10,1).
The hinge crosses at 11/7 s. The one-curve support is (−107/70,107/70);
the independent relaxation is [−21/10,21/10]. The example [0,0,0,2] is excluded
only by the common-path audit. Replacing 2 with 107/70 still excludes; 106/70
is compatible. This is an exact synthetic separation, not an instrument measurement.

Because c₃=1, subtracting Σᵢ₌₀²cᵢyᵢ from both raw support limits gives the sharp
conditional range for the fourth raw report (including its error). The field
`fourth_given_first_three_cf` is computed before the fourth value is consumed, so
changing that value never changes the range. This audit does not timestamp or freeze
a forecast before acquisition.

`certificate` includes normalized weights, hinge time relative to the first observed
point, both radii, projected errors, observed contrast, corrected contrast interval
[S−E₊, S−E₋], raw support and endpoint inclusion. Exact numbers use Clotho's
continued-fraction convention `[negative, ["coefficient in binary", ...]]`.
For example, `[true, ["0","10","10"]]` represents −2/5. Neither a compatible nor
an excluded packet identifies an intrinsic memory mechanism. An exclusion for a
specified r says nothing about all possible unknown rates, new instruments, devices
or future lots; this command does not fit a rate or issue a prospective forecast.
