# Comparing prospective I–V forecasts without dropping hard cases

The native commands below answer different questions. A good rank or a small
width is not an observed delivery, and an observed delivery is not a correct
forecast. Keep the two calibration arms on the same frozen identities,
clock, predictors, input masks, and outcome definition.

| Step | Command | What it reports |
|---|---|---|
| Fit and compare | `compare-iv-owner-calibration` | Joint vs. preallocated Bonferroni at equal total nominal error, one vote per physical owner |
| Count opportunities | `freeze-iv-forecast-opportunities`, then `score-iv-forecast-opportunities` | Offered, issued, and correct counts without silently removing holds or missing outcomes |
| Choose a sampling schedule | `plan-iv-curvature-span` | Minimum worst-case conditional width over a finite, equal-budget bank with externally certified receipts |
| Issue a new interval | `issue-iv-two-point-curvature` | Exact latent support from two actual past receipts and an external hard curvature cap |
| Design a codebook | `plan-iv-pinned-forecast-adc` | Worst target width for the same number of physical read codes, accounting for no timely delivery |

### Reproduce a two-read design

Save this as `design.json`. The signal is in amperes, time is in seconds,
and the cap is in A/s². Then run
`clotho plan-iv-curvature-span --input design.json --out plan.json`.

```json
{
  "schema": "clotho.iv-curvature-span-design.v1",
  "signal_unit": "A",
  "design_at_s": -2,
  "issue_at_s": 0.125,
  "target_at_s": 0.25,
  "recent_event_s": 0,
  "recent_receipt_by_s": 0,
  "recent_error": [-0.0625, 0.0625],
  "curvature_cap": 1,
  "bounds_available_at_s": -3,
  "independent_bounds_and_receipt_guarantees_qualified": true,
  "fixed_baseline": "short",
  "candidates": [
    {"id":"short","earlier_event_s":-0.25,"earlier_receipt_by_s":-0.25,"earlier_error":[-0.0625,0.0625]},
    {"id":"middle","earlier_event_s":-0.5,"earlier_receipt_by_s":-0.5,"earlier_error":[-0.0625,0.0625]},
    {"id":"long","earlier_event_s":-1,"earlier_receipt_by_s":-1,"earlier_error":[-0.0625,0.0625]}
  ]
}
```

The selected span is `middle`: full width 7/16 A, versus 1/2 A for either
alternative. The encoding `["0","10","11","10"]` is the continued fraction
[0; 2, 3, 2], with each term stored in binary. If the middle receipt can
occur at the issue deadline, it is not guaranteed timely. The example picks
`long` by its stable ID tie-break, but no longer reports a strict gain.
The planner uses no read values; testing the real predictor also requires
the actual captured values and receipt times.

For elapsed span h, lead τ, hard curvature cap M, and error spans d₀,d₁, the
full width is Mτ(h+τ) + (τ/h)d₀ + (1+τ/h)d₁. A wider separation reduces
the amplification of noise but eventually increases curvature uncertainty.
The result assumes one undisturbed C² trace, the stated signed Cartesian
measurement-error set, and two attained point reads. Two observations
alone cannot establish M. An aperture average or a reading on a different
sweep branch must not be relabeled as either point read.

### Keep the denominator

For total α = 0.10 and equal error allocation, the joint rank uses 90%
and the two Bonferroni ranks use 95% per axis. With fewer than 19 eligible
calibration owners the latter can lack a finite joint candidate; at least
9 are needed for the joint arm. Neither method promises a smaller
interval for every target. The opportunity scorer replays the existing
joint-calibrated vs. unexpanded same-input forecast pair; the separate
Bonferroni comparison is an aggregate evaluation, not another issue arm.
Held completeness is based on a declared
whole-owner episode roster. The file binding does not itself establish
when that roster or its outcome-independent strata were registered.

Report observed correctness both per offered opportunity and among
issued opportunities with a qualified outcome. Report missing or
unqualified outcomes separately, and keep the fixed offered denominator
when a method abstains. These are replay results for declared protocols,
not claims about a newly measured device batch or conditional coverage
within a selected subgroup.
