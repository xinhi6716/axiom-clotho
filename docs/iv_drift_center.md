# A future interior standard with a moving zero

A negative reading followed by a positive reading does not separate monitor gain from a drifting zero. Taking **one more anchor before issue** changes what can be predicted: the third acquisition separates level from time when the three achieved level–tick coordinates are noncollinear. The future interior standard is *not* that third anchor. This is a deterministic forecast of a standard's signed raw monitor report, not of a device state, a state separation rate, or an entire I–V curve.

```sh
"$BIN" forecast-iv-drift-center --input examples/iv-drift-center/query.json --out issue.json
```

In the synthetic example, an A/B/A protocol achieves −1, +1, −1 A at ticks 0, 2, 4. Each of the three reports, −1, +1, −1 A, has a signed report-minus-true error in [−1/32,+1/32] A. At issue tick 5 the question is: **if 0 A is attained at tick 6 on that same path, what can the monitor report?** With affine time drift, the unique weights are (−3/4, 1/2, 5/4), not the static average of the first two readings. The sharp latent interval is [−5/64,+5/64] A; a separate ±1/32 A target readout error gives [−7/64,+7/64] A. Both endpoints are attainable with all three reported anchors held fixed.

## What's frozen and what is observed

* `design_tick` freezes the target, qualifications, error model and validity horizon before the first anchor. Three *distinct event IDs* bind three actual reports. The same exact physical level may recur (ABA, BAB, AAB, etc.); a renamed copy of one acquisition is not a new event. The three actual event ticks must be strictly increasing; every report must be received between its own event and the issue, inclusive, and issue must strictly precede the target. Late/missing receipts, partial reports or a target outside the validity window produce HOLD with null forecasts. Receipt order need not equal event order. Output is create-new and contains SHA-256 of the exact input bytes. The digest is not independent proof of when the issue was generated.
* A path identifier names the complete monitor, plane, range, aperture, loading, clock and state/temperature regime. All three anchors and the prospective target must name that path; `same_transfer_qualified` attests to a common transfer law over the declared validity window. `achieved_points_qualified` covers *actually attained* anchor points and the registered future reference condition, not setpoint commands or proof of unseen target attainment. Use the forecast only prospectively at its exact proposed level and tick; a later evaluation would have to verify both separately. Do not input a target report. Unknown fields, including a held observation, are rejected.
* The anchor amplitude span must include both signs; the registered target may be any strictly interior amplitude, including but not limited to zero. Anchor amplitudes need not alternate, repeat, be symmetric, or be equally spaced in time. Each input fraction is `[signed i64 numerator, positive i64 denominator]`. Intervals are closed ordered pairs. Tick origin is arbitrary; `zero_acceleration_bound` is in report units per **tick squared**, over the entire acquisition-to-target window. It is required for issue: absent/null is HOLD, not an assumption of zero. Negative bounds or reversed numeric bands are invalid.
* Signed errors are reported minus latent. The four intervals (three anchors plus one future readout) must be **jointly Cartesian hard bounds** for the sharpness claim. A shared offset, uncertain reused load calibration, uncertain amplitude or common timing error is not four free signed errors; without this qualification, HOLD. Probability, Gaussian noise and sampling independence are not involved.

## Exact minimum support and endpoint witnesses

At level `x`, tick `t`, assume the latent monitor law `m(x,t) = g x + z(t)`. The gain `g` is constant and unrestricted in sign. There is no bound on the initial drift velocity. The zero trajectory has absolutely continuous velocity and `|z''(t)| ≤ K` almost everywhere. An explicitly certified `K=0` gives an affine zero over the whole window. This model does not silently import a gain prior, claim monotonicity or bound time variation by past observations.

Let `w` solve `sum w=1`, `sum w*x=x*` and `sum w*t=T`. On a full-rank achieved design the solution is unique. With anchor report `r_i` and signed error `e_i`, first form the interval of `sum w_i (r_i−e_i)`, choosing each end of each anchor error box according to its weight's sign. It is the exact target support at `K=0`. For `K>0` add the interval `[−K·L,+K·L]`, where

```text
P(s) = (T−s)_+ − sum_i w_i (t_i−s)_+
L    = integral from t0 to T of |P(s)| ds .
```

This follows by integrating `z''` twice: `m(x*,T)−sum w_i m(x_i,t_i) = integral P(s) z''(s) ds`. The kernel is piecewise linear, so its absolute area is rational: split at each event tick **and** at each interior sign reversal. Choosing `z''(s)=±K·sign(P(s))` achieves either curvature extremum. After choosing the corresponding three signed errors, invert the same three-anchor design to obtain one intercept, gain and initial velocity that match all three reports. Adding the independent future error gives the exact reported interval. Convex combinations of the two constructions fill every point between them. This is a minimum closed enclosure for this model and these independent boxes, not a confidence interval.

`weights_cf`, `kernel_l1_cf`, `acceleration_radius_cf`, `latent_cf` and `raw_cf` expose each step. Every scalar ending in `_cf` uses a sign flag and a list of binary-integer continued-fraction coefficients. The lower and upper `endpoint_witnesses` each give the latent response **at the first anchor's level and tick** `at_anchor0_cf`, then `gain_cf`, `initial_velocity_cf`, three `anchor_errors_cf`, one `target_error_cf` and a chronological list of `[left tick,right tick,constant acceleration]`. To replay a witness, start at that initial response, add gain times the change in level, and integrate the specified velocity and acceleration from the first tick. Add the appropriate signed readout error last.

## Falsifiers and design choices

* With only (−1,0) and (+1,1) giving exact reports −1,+1, every affine law `m(x,t)=x+h(x+1−2t)` fits. At (0,3) these future reports span all real values (−5h). Even a positive-gain restriction alone does not give a two-sided finite interval in this example. The two-anchor chord silently fixes the clock slope. A third *collinear* anchor also fails to identify all three coefficients, so this command holds on singular designs; it does not assert every conceivable target under a rank-deficient design is unbounded.
* Schedule matters. At unit ticks 0,1,2 and target (0,3), symmetric anchor errors ±e give latent half-width 5e/2 for ABA, 4e for AAB and 5e for BAA, even with identical anchors, K=0 and no target error. BAA's kernel changes sign at tick 4/3: `integral P=1/2` but `integral |P|=7/6`; the latter determines the worst-case drift radius. Doubling the ABA spacing to ticks 0,2,4,6 gives L=7 tick² (four times its unit-tick value of 7/4).
* The amplitude law can fail silently at a future center. For example, `x` and `x+η(1−x²)` agree at all ±1 anchor levels regardless of order and disagree at zero. A sudden unbounded post-anchor drift, path switch or a level-dependent drift can also invalidate the interval. No readings in this fixture are experimental evidence for the affine-in-level or bounded-drift assumption.

For the stable-zero, positive-secant forecast and independent later bow test, see [the separately issued center standard](iv_center_standard.md).
