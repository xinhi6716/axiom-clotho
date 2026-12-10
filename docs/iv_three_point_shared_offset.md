# Three noisy point reports with one calibrated offset

The signed report error is not three independent copies of a calibration
bound. This command uses three actual, already received point reports from
one unchanged scalar trace, one constant offset from a hard calibrated
interval, and three independently bounded residual errors. The curvature cap
is independently qualified in signal units/s². Each bound is an engineering
constraint, not a sampling distribution.

    clotho issue-iv-three-point-shared-offset --input QUERY.json --out NEW.json

The command requires ordered physical events (not file/receipt order), a
qualified common clock with evidence for ties, receipt of the complete prefix
and its bounds by issue, and a target strictly after issue. For raw targets,
the declared channel identity and target error model must also be qualified
and available by issue. It does not take a future reading, a target label,
or a future calibration measurement. Qualification flags attest to prior
evidence; the command cannot inspect an instrument or infer calibration
validity from its input values.

## Specify which future quantity is actually needed

For the three past reports, write `y_i=z(t_i)+o+u_i`. Here `o` is ONE
unknown value in the declared `common_offset` interval; each
`points[i].residual` specifies a hard interval for the independent
report-minus-latent residual `u_i` **after removing the common offset**.

The same calibrated offset can be eliminated from the constraints by changing
variables to `q=z+o`. Then the feasible past values of `q` are the ordinary
Cartesian boxes `[y_i-u_hi,y_i-u_lo]`. The curvature cap is unchanged.
Any feasible `q` trajectory can be translated by any allowed offset without
losing a past report. This proves the following sharp supports by shifting the
existing three-point support, not by independently widening all readings:

| Target plane | Future quantity | Offset term |
| --- | --- | --- |
| `{"kind":"latent"}` | Physical point `z(T)` | `q(T)-o`: the uncertainty remains once. |
| `kind: "shared_raw"` | A future raw point report from the **same** calibration | `q(T)+u_T`: the same constant offset cancels. |
| `kind: "reset_raw"` | A future raw point report after an independently bounded reset | `q(T)-o+o_new+u_T`: both offsets remain. |

Raw planes require `independently_qualified`, `model_available_at_s`
and a signed target `residual` interval independent of the entire past
set. A reset also needs a `new_offset` interval: a **replacement** offset,
not a change to add on top of the old one. A missing bound is not zero.
Unknown cross-terms, drift, saturation, or averaged apertures are outside
this command. Canceling the offset does not cancel independent residuals.

If the shared model is infeasible, the command does not silently switch to
three independent offsets. A genuinely nonrational primary endpoint holds
without a numeric forecast. If only the independent comparator has a
nonrational endpoint, the primary exact forecast still issues with that
comparator unavailable. The comparison keeps the same horizon, inputs and
curvature cap. The independent-offset control drops all shared offset links;
for `shared_raw` a second, tighter target-unlinked control drops *only*
the connection from the common past offset to the future raw offset.

## Exact examples

With event times −2, −1, 0 and target 1, cap 1, all reports 1, a shared
offset in [−1/2,1/2], and zero residuals, the possible latent points are
**(−1/2,5/2)**; the same-chain raw reports are **(0,2)**; a reset to an
independent offset in the same interval gives raw **(−1,3)**. Forgetting
just the target link doubles the same-chain raw support's width from 2
to 4. Treating all offsets as independent gives an even wider raw
**[−2,4]**. These are different conditional predictions on the same
input; none establishes that a future hardware reset or same-chain
calibration actually occurred.

The checked-in example under `examples/three_point_shared_offset` also has
nonzero widths in *all four* residual boxes. It issues **(0,5/2]** on the
shared raw plane versus **(−1,7/2]** when forgetting only the target link.
The physical latent support for those same past reports is **(−1/2,23/8]**.
The raw forecast excludes zero, but gives **no uniform positive margin**.

Exact limits are encoded as signed binary continued fractions. Always pair
`support_cf` with `endpoints_attained`. Each conditioning world gives the
same offset for all past reports, their individual residuals, the
offset-corrected past values, and the corresponding latent future **limit**;
an open equality is not a realizable future witness. These are conditional
mathematical certificates, not accuracy or device validation.
