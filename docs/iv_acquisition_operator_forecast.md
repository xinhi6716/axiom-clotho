# Forecast the acquired operator, not its timestamp

A point, an integration window, and a weighted mean of sampled points
are different measurement operators. A receipt timestamp says when a
value became available, not which part of the signal it measured.

Use `issue-iv-curvature-aperture` for two completed, received, registered
past operators and one genuinely future operator. With an independently
qualified hard curvature cap and signed error boxes it returns the
exact latent target interval. Its quadratic endpoint witnesses match both
original measurement operators. It does not require example target
values, infer the cap from two measurements, or treat an average as a point.

## Label-free design example

Save this as `bank.json`, then run
`clotho plan-iv-curvature-aperture-bank --input bank.json --out plan.json`.

```json
{
  "schema": "clotho.iv-curvature-aperture-bank-query.v1",
  "case_id": "aperture-choice",
  "signal_unit": "A",
  "design_at_s": -1,
  "issue_at_s": 0.375,
  "bounds_available_at_s": -2,
  "qualified_design": true,
  "curvature_cap": 1,
  "recent_window": {"kind": "boxcar", "start_s": -0.25, "end_s": 0.25},
  "recent_receipt_by_s": 0.3125,
  "recent_error": [-0.03125, 0.03125],
  "target_window": {"kind": "point", "at_s": 0.5},
  "fixed_baseline": "middle",
  "candidates": [
    {"id": "short", "window": {"kind": "point", "at_s": -0.25},
     "receipt_by_s": -0.25, "error": [-0.03125, 0.03125]},
    {"id": "middle", "window": {"kind": "point", "at_s": -0.5},
     "receipt_by_s": -0.5, "error": [-0.03125, 0.03125]}
  ]
}
```

| First read | Exact operator width | Separate average-to-point conversion |
|---|---:|---:|
| short | 5/8 A | 3/4 A |
| middle | 31/48 A | 35/48 A |

Both policies choose from the same two-read bank with the same target
and error bounds. The exact plan chooses `short`; the conservative
conversion chooses `middle`. This is a decision reversal under declared
hard bounds, not a measured reduction in device forecast error. If the
short receipt can arrive at issue, the planner rules it out, even though
it would give a smaller conditional interval.

The difference comes from the variance of the time coordinate within
each acquisition window and the signed extrapolation weights. Window
support must be ordered and non-overlapping (touching support edges are
allowed). Merely ordering reported means is insufficient: overlapping
windows can change the sign of the curvature kernel, and two designs with
the same means and variances can have different sharp errors.

## Compare actual acquisition constraints

- `issue-iv-two-point-shared-drift` keeps the same offset and drift in
  both readings. Compare its exact support to a safe marginal boxing of
  those same readings; that control permits different nuisance values.
- `plan-iv-pinned-adc-menu` selects from independently qualified nominal
  comparator settings; the ideal real-valued solution is a lower bound,
  not evidence that thresholds are programmable at arbitrary precision.
- `freeze-iv-paired-service-arms` and `bound-iv-paired-service-success`
  keep the original offered denominator and force both arms to use the
  same unknown truth. Their finite-cohort ranges are not confidence
  intervals, and a manifest hash alone is not timestamp proof.
