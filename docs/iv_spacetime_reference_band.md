# Signed cubic spatial reference band with an explicit clock drift

`predict-iv-spacetime-reference-band --input QUERY.json --out NEW.json`
takes the independently attained nodes `[-1,+1,-r,+r]` and their reports,
path, time and route qualifications. The model for the response is
`s(x)+β(t−t*)` relative to a target tick t*. The normalized spatial fourth
derivative is externally bounded and read errors are qualified Cartesian
hard intervals. The caller must separately qualify a *common additive affine*
drift over all reads through the requested future target, not just a shared
clock or fixture label. If a signed beta band is supplied, it needs an
independent hard bound in response units per actual tick; null means **no
finite slope bound**. It does not mean zero drift. The qualification
`read_and_target_clock_ticks_exact_qualified` must cover exact acquisition
times and the stipulated target tick, not merely matching clock IDs or
quantized readings in the same bin. A one-tick bin can disguise an arbitrarily
large residual when the common slope is unbounded. Absent/false yields HOLD;
interval-valued timestamps would require a different model.

For target x, use exact Lagrange weights L_i. A report interpolant has zero
offset coefficient but its slope still enters as
`D=t*−Σ(L_i t_i)`. Response support adds the full signed βD interval,
`Σ |L_i| e_i`, and the [fourth-order spatial remainder](https://dlmf.nist.gov/3.3.E5).
Signs may remain unresolved at zero, or at any given target threshold. For
each target, a witness picks a common slope, four signed read errors, and
the coefficient multiplying the spatial nodal quartic. Endpoints are
attainable for the declared class, independently per target. The command
does not assert arbitrary temporal stability, remove drift that interacts
with stimulus level, or report simultaneous confidence.

The included query has actual archived times, not just the nominal order:
the outer references were earlier and the inner two later, sampled from
the same additive drift. A signed spatial interpolant can cancel an unknown
drift for a **future** target only if its clock sensitivity is exactly zero.
An unmatched later tick falls back to HOLD instead of silently assuming
the same unknown slope is zero.
