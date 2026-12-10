# Forecast a future point using both rate and curvature

`clotho issue-iv-two-point-rate-curvature --input QUERY.json --out NEW.json`

This command predicts the **latent** current or voltage at one specified
time, using only exact attained point values of the same undisturbed trace
that were received by issue time. It requires independent, prequalified
bounds `rate_cap = L` in signal units/s and `curvature_cap = M` in signal
units/s², applying to the same registered C² signal from the first point
through the target. Neither cap is fitted from the two points. Do not
replace a true past point by an average, a noisy report with omitted error,
or an observation whose availability is unknown.

For point reports with qualified signed-error intervals, use
[the two-point rate-box command](iv_two_point_rate_box.md); do not feed
reported centers into this exact-point interface.

## Query example

```json
{
  "schema": "clotho.iv-two-point-rate-curvature-query.v1",
  "case_id": "matched-synthetic-points",
  "signal_unit": "A",
  "issue_at_s": 0,
  "target_at_s": 1,
  "rate_cap": 1,
  "curvature_cap": 1,
  "bounds_available_at_s": -2,
  "independent_bounds_qualified": true,
  "qualified_clock": true,
  "ordered_ties": true,
  "points": [
    {"event_at_s": -1, "available_at_s": -0.5, "reading": 0},
    {"event_at_s": 0, "available_at_s": 0, "reading": 0}
  ]
}
```

The clock requires earlier then later event, every event before its own
receipt and receipt before issue, and every bound known by issue.
Equalities in those requirements need established ordering of tied events;
issue is always strictly before target. The output has no target label
or hidden payload dependency. Incompatible exact points abstain; if
either sharp endpoint requires an irrational value, this rational
transport version abstains, not rounds and issues. Finite binary64 inputs
are interpreted as their actual rational values, not rounded-decimal
arithmetic. `support_cf` gives the infimum and supremum; each
`endpoints_attained` bit says whether to include that endpoint. Entries
ending in `_cf` are exact signed values `[negative, [binary
continued-fraction terms]]`. `limiting_recent_velocity_cf` is a diagnostic
of the two optimizing limit paths, not two measured velocities or an
attainment certificate. A strict gain compares widths against the
intersection of two closed bounds computed from the same points and caps,
not against either weaker single-bound prediction alone.

## Why there can be a gain

Put the recent time at zero, denote the past span by (h) and future
span by `tau`, and let (D) be recent minus earlier signal. If
`|D| > L*h`, there is no feasible trace; otherwise the straight line is
feasible. For any recent velocity (p), the past and future constraints
give the integrals

```text
g(p) = integral from 0 to h of max(-L, p - M*s) ds
u(p) = integral from 0 to tau of min(L, p + M*s) ds .
```

Both are strictly increasing in (p) on `[-L,L]` for positive caps and
nonzero spans. The largest admissible (p) is (L) if `g(L) <= D`;
otherwise it is the root of `g(p) = D`. In the full ramp branch that root is
`D/h + M*h/2`. With an interior lower plateau the root is
`-L + sqrt(2*M*(D + L*h))`. Integrating the future envelope gives the
upper endpoint; reflect the contrast for the lower endpoint.
These bounds couple the actual past path to possible future paths.
Simply intersecting separate forecasts ignores that coupling.

The limiting envelopes are continuous velocities with Lipschitz constant
(M). With a nonsaturated past average they can be smoothed while preserving
both hard bounds: extend them by constants, convolve with a nonnegative
smooth kernel, then mix with the constant (L) or (-L) by the vanishing
weight needed to restore (D) exactly. At a saturated past average keep
the whole past velocity constant and smooth the future envelope with a
one-sided kernel whose support is positive. Thus the bound remains a
sharp limit for C². The interval interior is attained by mixing admissible
paths. Degenerate caps have the unique affine solution. A clipped internal
ramp forces an acceleration jump. Matching the cap exactly at the first
or target boundary does not, because the model does not constrain
derivatives outside that closed time domain. For (p=L), equality in
`g(L) = D` forces a nonzero left acceleration at the recent event and
zero right acceleration. With strict slack, one can instead start the
upper plateau just before that event, smoothly approach it and mix with
constant (L) to match the past area; the upper endpoint is then attained.
At the opposite saturated past, immediate acceleration after the
forced-constant past cannot attain the extremum in C².

The example gives joint support `(-7/8,7/8)`, whereas the separate hull
intersection is `[-1,1]`. The limiting future velocity is
`min(1, 1/2+t)`. A smooth transition of acceleration across
`[1/2-epsilon, 1/2+epsilon]` gives a realizable current
`7/8 - epsilon²/6`. At target 0.5 instead, there is no internal clip,
and joint support is `[-3/8,3/8]`, both endpoints attained.

All examples are synthetic. This is conditional set prediction, not
a probabilistic interval, laboratory qualification, or evidence of
silicon accuracy.
