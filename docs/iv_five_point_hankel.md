# Five-point signed fixture diagnostic (post-acquisition)

Four equally spaced readings can exactly fit an affine baseline plus one
decaying exponential even when the truth is two distinct fixture modes. A
fifth reading supplies a necessary rank test without dividing by a possibly
zero or small second difference. The test concerns the **combined model**, not
whether memory is present in a device.

## What is tested?

On a single undisturbed, common path with attained point times
$t_k=t_0+kh,\ h>0$, suppose the device/latent contribution is independently
qualified as affine over the entire run and the residual fixture is
$A r^k,\ 0<r<1$. Then true raw values have the form
$y_k=o+d k+A r^k$. The sign of $A$ is unrestricted. Put
$a=y_0-2y_1+y_2,\ b=y_1-2y_2+y_3,\ c=y_2-2y_3+y_4$. The three
second differences equal $A(1-r)^2(1,r,r^2)$, so their Hankel determinant
$D=ac-b^2$ must vanish. For several modes with signed second-difference
amplitudes $w_j=A_j(1-r_j)^2$,
$D=\sum_{i<j} w_i w_j(r_i-r_j)^2$. Therefore either sign can reject the
single-mode restriction; neither sign identifies the physical origin.

A nonzero sign is certified only if **all** values compatible with the joint
hard error bounds have that sign. If zero lies in the outer interval, the
result is **inconclusive**, not a one-pole fit: a conservative multi-read
enclosure need not attain zero, a
ratio may be inadmissible, or the second differences can be degenerate.
Unknown or nonlinear latent signal, unsupported clock, integrated windows,
disturbed states and unqualified joint errors do not acquire qualification
from a successful fit. A raw determinant need not vanish under bounded
nonzero latent curvature. This is **not** a curvature-certified extension of
the four-point model, evidence of intrinsic memory, a prospective forecast,
or a hardware validation.

## Exact measurement-error enclosure

Each signed input band $[l_i,u_i]$ bounds **report minus true raw value** for
the same acquisition. All five bounds must hold simultaneously; independence
is not required. Recenter the raw box at
$m_i=y_i^{\mathrm{report}}-(l_i+u_i)/2$ with radii $s_i=(u_i-l_i)/2$. In the
following formulas $a,b,c$ are the second differences of **m**, not of the
reported centers when errors are asymmetric. The second-difference
perturbation radii are $R_j=s_j+2s_{j+1}+s_{j+2}$. The shared raw points
give the exact linear gradient

    g = [ c, -2(c+b), c+4b+a, -2(b+a), a ]
    L = sum_i |g_i| s_i

When all five radii vanish the true raw readings are fixed; a known signed
bias can still make their determinant differ from the reported one. If only
read $j$ varies, every value of its true deviation $t\in[-s_j,s_j]$ gives

    D(t) = D(m) + g_j t + q_j t^2,    q = [0, -1, -3, -1, 0].

These quadratic coefficients follow by moving that same raw point in every
second difference that uses it. Evaluate both closed endpoints and, when
$q_j\ne0$, the stationary point $-g_j/(2q_j)$ if it lies in the segment.
Continuity gives the complete closed range over the supplied box. Example:
$[0,0,2,0,0]$ with only its middle error $[-1,1]$ gives $[-27,-3]$, enough
to rule out rank one. For a middle report $1/2$ instead, the range is
$[-27/4,0]$: both error endpoints give negative determinants, but the
interior true read zero attains zero. A corners-only test would wrongly
reject. Neither case determines where a second mode originates.

For two or more nonzero radii, the remainder is $\delta a\,\delta c-(\delta b)^2$, so its lower bound is
$-R_0 R_2-R_1^2$ and its upper bound is $R_0 R_2$. Intersect the
resulting enclosure around $D(m)$ with interval multiplication of
$[a-R_0,a+R_0]\,[c-R_2,c+R_2]$ minus the squared interval
$[b-R_1,b+R_1]^2$ (minimum zero when it straddles zero). Both enclosures
are rigorous. The intersection is not generally claimed sharp. For example,
raw values $[0,0,1,0,0]$ with simultaneous errors $\pm1/8$ give
$(a,b,c)=(1,-2,1)$. Treating the differences as free gives $[-6,0]$.
Accounting for their shared raw samples gives $[-5,-5/4]$, already enough
to exclude rank one.

## Runnable exact fixture

    clotho audit-iv-five-point-hankel --input packet.json --out new.json

Each number below is an exact pair of signed 64-bit integers [numerator,
strictly positive denominator]. There are exactly five ordered observations.
All four flags refer to independent, externally established qualifications,
not values to set because a signal looks smooth.

```json
{
  "schema":"clotho.iv-five-point-hankel-query.v1",
  "case_id":"synthetic-two-mode-reference",
  "signal_unit":"A",
  "affine_latent_independently_qualified":true,
  "attained_point_samples_qualified":true,
  "common_undisturbed_path_qualified":true,
  "simultaneous_error_qualified":true,
  "point_times_s":[[0,1],[1,1],[2,1],[3,1],[4,1]],
  "readings":[[2,1],[1,1],[5,8],[7,16],[41,128]],
  "report_minus_truth":[
    [[-1,1000],[1,1000]], [[-1,1000],[1,1000]],
    [[-1,1000],[1,1000]], [[-1,1000],[1,1000]],
    [[-1,1000],[1,1000]]
  ]
}
```

Here two fixture modes at rates $1/4,3/4$, amplitudes $1,1$, have
**no device contribution**. The first four readings are also explained by
$o=71/98,\ d=-3/28,\ A=125/98,\ r=3/10$. The actual fifth is $41/128$;
that fitted one-pole fifth is $49/160$; the difference is $9/640$.
The command returns raw $D=9/1024$, true-D enclosure
$[577/128000,1673/128000]$ and `positive_rank_one_excluded`.
Both enclosure endpoints in this particular symmetric fixture are attained
by alternating endpoint perturbations. Opposite signed amplitudes $2,-8$
at the same two rates yield raw values $[-6,-11/2,-35/8,-107/32,-323/128]$
and $D=-9/64$ at zero error: a **fixture-only** negative rejection.

The output schema is `clotho.iv-five-point-hankel-audited.v1`.
`second_differences_cf` and `determinant_cf` describe the reported values;
`determinant_support_outer_cf` bounds the true raw determinant. The additive
`determinant_support_kind` field is `exact_point` (no variable read),
`exact_one_varying_read` (one) or `conservative_outer` (two or more);
it is null on HOLD. Exactness refers only to the supplied Cartesian hard box,
not to a probability model or to unknown cross-read restrictions. Exact values
use `[is_negative, ["binary CF quotient", ...]]`, applied to the magnitude;
e.g. $9/1024$ is `[false,["0","1110001","1","11","10"]]`. Determinants
have units A² or V², not A or V. Closed-endpoint equality is
`zero_not_excluded`. An unqualified, missing or nonuniform packet yields
`hold_*` and null results. Malformed qualified inputs are rejected without
publishing a report; existing output paths are not overwritten.
