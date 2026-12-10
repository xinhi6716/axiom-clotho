# A later response need not follow an affine history difference

`clotho predict-iv-curvature-history-target --input QUERY.json --out NEW.json`
predicts the future **reported** terminal current or voltage on history H2, using
three attained matched H2–H1 differences and the actual earlier H1 report at
the registered target delay. H2's target report is never an input.
[Runnable synthetic query](../examples/curvature-history-target/synthetic-query.json).

### What must have been frozen before either history

Use the acquisition/receipt, age, preparation, device/path/reference,
Cartesian signed-error and matched-readout contracts of the
[paired history predictor](IV_PAIRED_HISTORY_TARGET.md). Register exactly four
nonnegative increasing delays, a common tick scale, and a signed curvature
interval in A/tick² or V/tick². `discrete_curvature_prespecified` attests that
the interval was set from independent evidence, **not** estimated by looking
at these H1/H2 histories. The boolean records that claim; the CLI does not
certify its physical source. No default interval is supplied. H1's complete
trace must arrive before H2 starts; H2's first three reports must arrive
strictly before issue, which precedes H2's registered target acquisition.

At the prefix, let the corrected reading be `x = report − signed_error`.
The shared additive fixture can vary arbitrarily by registered delay and
cancels out of the matched difference `z_i=x2_i−x1_i`.
At the **target only**, independently qualify a signed additive departure of
the H2 fixture relative to H1, `target_fixture_difference` (A or V). Declare
`[0,0]` only when actual target commonality is qualified. A free unmeasured
target-only fixture jump can move the report anywhere without changing the
prefix, so a missing band or false qualification returns **hold**, not a
confidence interval. This field is not target data. Candidate state curvature
and target-only fixture change must not count the same effect twice.

### The identified set

For ordered knots `t0<t1<t2<t3` define secant slopes
`s_i=(z[i+1]−z[i])/(t[i+1]−t[i])`. The only shape restrictions are

    Klo ≤ 2(s1−s0)/(t2−t0) ≤ Khi
    Klo ≤ 2(s2−s1)/(t3−t1) ≤ Khi .

Each triple may attain a different curvature in the same signed band. No
continuous derivative, intersample waveform, or physical mechanism is
claimed. Prefix error boxes give three independent hard intervals in the
declared Cartesian outer model. Their product is clipped by the first
curvature slab. The surviving box corners plus intersections of the slab faces
with box edges contain all vertices, including degeneracies. For fixed prefix,
the exact missing differential is

    z3 = z2 + (t3−t2)(z2−z1)/(t2−t1) + k123 (t3−t2)(t3−t1)/2 .

Both multipliers are positive. Optimize exactly at the prefix vertices and
the two signed curvature endpoints; all intermediate targets are feasible by
convexity. With independently admissible signed errors the released interval is

    H2 target report = H1 target report − H1 target error
                     + z3 + target-only fixture difference + H2 target error .

Every endpoint certificate includes both histories' corrected readings and
signed errors, all four differential values, and the two attained curvatures.
Unrecorded cross-channel dependencies may narrow the feasible set: sharpness
is for the specified Cartesian model. A feasible interval does not certify
hardware coverage. A disjoint prefix produces `incompatible_prefix` and no
forecast. A malformed fraction/label, an H2 target-bearing packet, or
overwriting an existing output fails without creating/replacing the result.

### Worked falsifier and controls

The synthetic query registers delays `0,1,3,6`, prefix differences
`0,[0,2],6` and signed curvature `[1/2,1]`. The first triple forces
`1 ≤ z1 ≤ 3/2`; the future differential is **[33/2, 21]**. Adding the
actual H1 target, both terminal errors, and the target-only fixture range
gives **[185/4, 53] A**. These deliberately large fixture values are numerical
examples, not device measurements.

* Drop the first prefix and its curvature constraint but keep the same target
  law and nuisance bands: **[91/2, 109/2] A**. This is the latest-pair control.
* Require both curvatures to be zero, on the full prefix and with the same
  nuisance bands: **[167/4, 44] A**. This is the full affine control, not a
  nested bound when the independently supplied curvature band excludes zero.
  A non-affine prefix may yield a valid curved prediction and an infeasible
  (null) affine control.
* Leave target-only fixture drift unqualified: **hold**, even with perfect
  prefix reads. Conversely, changing a known offset translates the report,
  not its differential.

Rationals in queries use `[signed numerator, positive denominator]`; outputs
use the project's exact signed binary-quotient continued fractions. Regression
tests compare the sharp endpoints to an independent four-coordinate
Fourier–Motzkin elimination and the affine special case to the earlier kernel.
