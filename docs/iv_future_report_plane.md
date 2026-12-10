# Specify which future current or voltage is being predicted

`issue-iv-two-point-shared-drift` predicts a latent future point. A later
**raw instrument report** is a different target: if the same calibration
offset and drift still apply, those terms cancel between the past reports
and the future one. If the acquisition will reset either component, the
same cancellation does not hold for that component. A read timestamp
alone cannot distinguish these cases.

Run `clotho issue-iv-two-point-report-plane --input query.json --out new.json`:

```json
{
  "schema": "clotho.iv-two-point-report-plane-query.v1",
  "case_id": "third-report",
  "signal_unit": "A",
  "issue_at_s": 1.5,
  "target_at_s": 2,
  "bounds_available_at_s": -1,
  "qualified_clock": true,
  "ordered_ties": false,
  "independent_bounds_qualified": true,
  "reference_at_s": 0,
  "offset": [-1, 1],
  "drift": [-1, 1],
  "curvature_cap": 0,
  "points": [
    {"event_at_s": 0, "available_at_s": 0.25, "reading": 0, "residual": [0, 0]},
    {"event_at_s": 1, "available_at_s": 1.25, "reading": 0, "residual": [0, 0]}
  ],
  "target": {
    "mode": "raw_same_plane",
    "qualified": true,
    "model_available_at_s": 0,
    "residual": [0, 0]
  }
}
```

Only the target object changes between the following regimes:

| Mode | New target bounds | Sharp support in this synthetic example |
|---|---|---:|
| `latent` | No raw target fields | [−3, 3] A |
| `raw_same_plane` | Target residual only | [0, 0] A |
| `raw_reset_offset` | Target residual plus `offset:[-1,1]` | [−2, 2] A |
| `raw_reset_drift` | Target residual plus `drift:[-1,1]` | [−4, 4] A |
| `raw_reset_both` | Target residual plus **both** new boxes | [−6, 6] A |

All raw modes require separately qualified target model metadata.
The reset intervals bound the replacement coefficient itself, **not** its
change from the old one. All offsets and slopes use the same explicit
`reference_at_s`; a change of time origin without transforming the joint
bounds changes the model. Reset boxes and every residual box are Cartesian
hard sets, not claims of stochastic independence or Gaussian errors. A
shared component cannot carry a second box. Missing raw residual or
replacement bounds give a hold rather than a latent or shared forecast.
Unqualified or late data never generate numerical output. The two past
events must be received by issue, and the target occurs strictly after
issue. The result states the selected target mode without echoing the
query or late payload.

## Why the endpoints are sharp

Write (r) for the reference and (y_i=z(t_i)+o+d(t_i-r)+u_i) for the
earlier two reports. The weights ((-s,1+s)), (s=(T-t_1)/(t_1-t_0)>0),
reproduce affine functions at (T). Their combination of the past raw
reports equals the corresponding combination of the latent values plus
(o+d(T-r)-s u_0+(1+s)u_1). The remainder for latent (z(T)) has absolute
bound (M(T-t_0)(T-t_1)/2). For a raw target, add
(o_T+d_T(T-r)+u_T). The sign of (T-r) matters for asymmetric drift
boxes; when it is zero, drift has no target contribution.

Each endpoint selects original box corners using these signed coefficients.
A quadratic through the two corresponding latent points with second
derivative (+M) or (-M) attains it. Interpolation between the witnesses
also stays feasible, so no interior values are omitted.
`witnesses_cf` contains the original past calibration and residuals,
latent earlier/latest/target values, latest physical slope and curvature,
and the raw target terms where appropriate, lower then upper. Exact
numbers are signed continued fractions `[negative,[binary integer terms]]`.
Clock differences are made in exact rationals from binary64 inputs.

The comparator `target_unlinked_support_cf` preserves the actual joint
calibration across both past reads. It only replaces components shared
with the raw target by independent copies with the **same** bounds, so
it isolates the value of the future link. It is [−6, 6] A for every raw
mode in this example, including the fully independent reset where it ties.
It is absent for a latent target.

Separate evidence must establish point acquisition, same undisturbed
latent trace, time/receipt ordering, calibration linkage, residual and
reset boxes, and the curvature cap. A calibration reset that changes the
latent trajectory is outside this model. This synthetic comparison gives
neither an instrument accuracy rating nor a device-level prediction score.
