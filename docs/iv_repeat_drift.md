# Identify shared monitor drift without assuming a response curve

`identify-iv-repeat-drift --input QUERY.json --out NEW.json` returns the
**complete set** of drift slopes consistent with the included reference reads.
This is a deterministic, conditional identification result, not a drift rate
measured on a device or a regression estimate with a confidence interval.
The [worked synthetic input](../examples/iv-repeat-drift/shared.json) is runnable.

On one independently qualified path, clock and epoch let

```text
report_i = a[level_i] + b * (actual_tick_i - anchor_tick) + error_i .
```

Every registered standard gets an unrelated nuisance value `a`. Only the
slope `b` is shared. A same-path label does not establish additive temporal
drift, stable level response, accurate event times, or joint Cartesian error
bounds. The four qualifications must all be true on the stated validity
window. A different clock, epoch, path, unit or attained level, late/absent
receipt, or missing qualification yields HOLD with no slope or witness. Two
different levels cannot be attained on the same scalar path at one exact tick.
Timing jitter, gain drift, level-dependent drift, specimen history, correlated
errors with an unrepresented support, or curvature in time need a different
contract. The supplied query and ready ticks are not independent proof that
a plan was frozen.

Each signed bound is on `reported − true`; it need not be symmetric. Let
`[L_i,U_i]=[report_i-error_max_i,report_i-error_min_i]`. For each same-level
pair with later tick j and earlier tick i, it gives exactly the lower/upper
slope constraints `(L_j-U_i)/(t_j-t_i)` and `(U_j-L_i)/(t_j-t_i)`. Retain
**all** pairs, not only adjacent observations or readings at different levels.
At any fixed slope the remaining constraints are intervals for each nuisance
intercept. Real intervals have a common intersection exactly when every lower
edge is at most every upper edge. This proves sufficiency, not merely an outer
bound. Arbitrary-width rational arithmetic avoids overflow even if the event
span exceeds an i64. Results use signed continued fractions; each positive
coefficient string uses binary digits.

* **identified**: closed slope interval in response units **per clock tick**,
  active lower/upper read-index pairs, an intercept and signed error for every
  read at each endpoint. Interpolate the witnesses for intermediate slopes.
* **unbounded**: slope can be any real number; the zero-slope witness and
  `intercept_direction_cf` reconstruct all slopes without changing the read
  errors. This is not evidence for zero drift.
* **inconsistent**: two same-tick bands conflict or a lower slope bound exceeds
  an upper one. Read indices name the conflicting observations. No slope is
  published. Equality can still identify an exact slope.
* **hold_…**: missing physical qualification or evidence; distinguish it from
  numerical incompatibility under a qualified model.

The example's first level admits [3/2,5/2] µA/tick (the noisy middle read does
not erase the longer-baseline bound). A second level, with a different static
response, admits [2,3]. The shared result is [2,5/2], with constructive
witnesses. Do not substitute cross-level differences, export this slope to a
different fixture or clock scale, or treat a cherry-picked sub-roster as a
certificate of consistency of discarded observations. A downstream forecast
must bind the same evidence and valid physical transfer before using this rate.
