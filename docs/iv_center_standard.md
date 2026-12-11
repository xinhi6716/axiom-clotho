# Can a third standard refute the signed monitor calibration?

Two attained standards can establish a secant without testing what happens in between. These commands **predict the raw report for a separately acquired interior standard before seeing it**. They do not use the third point to refit the straight line. A later score distinguishes an affine contradiction from a specific, still-monotone quadratic correction. This is a reference transfer test, not a measurement of a device's switching mechanism.

## Run the synthetic example

From the repository root (set `BIN` to your built native CLI):

```sh
"$BIN" issue-iv-center-standard --input examples/iv-center-standard/query.json --out issue.json
HASH=$(sha256sum issue.json | cut -d' ' -f1)
sed "s/REPLACE_WITH_SHA256_OF_ISSUE_BYTES/$HASH/" examples/iv-center-standard/reveal.json > reveal.json
"$BIN" score-iv-center-standard --input examples/iv-center-standard/query.json \
    --issue issue.json --reveal reveal.json --out score.json
```

At physical levels −1 and +1 A the exact raw reports are −1 and +1 A. The affine prediction for an independently attained 0 A center is exactly 0 A. A subsequent +1/4 A report excludes that affine law; it **does not exclude a monotone transfer**. Both `y=x` and `y=x+(1−x²)/4` agree at the anchors. The latter reproduces the center exactly and increases throughout [−1,1]. A +3/4 A center would also rule out the entire *monotone quadratic-bow family specified here*; it need not rule out all monotone curves. Conversely, even an exact *passing* center does not establish global linearity: e.g. `y=x+0.1 x(x²−1)` is strictly increasing on this interval and agrees with the line at all three points.

## What has to be frozen

* `reference_ids`, `levels`, and signed readout `errors` are in **left, right, center** order. The three physical standards must be distinct, with independently admissible hard errors, not repeated labels for the same uncertain load. Negative and positive anchor levels must be certified attained **points**. The center's exact level is predeclared; its separate attainment certificate is checked at reveal. A center near, but not equal to, the registered level is not rounded or substituted. Correlated load/error budgets or uncertain true levels require a different model. Exact physical scalars are `[numerator,positive_denominator]` using signed 64-bit integer inputs. A band is two such scalars, ordered low to high.
* The boundary conditions, positive **secant** gain band, signed errors, route (monitor, reference plane, range, setup), units and event plan are registered at `design_tick` before either anchor. Two observed anchor reports with `event ≤ received ≤ issue` are used. The full route/validity, units A or V and independent, matched attainment are caller attestations, not inferred from names or self-reported ticks. In particular the range, temperature, aperture and loading must remain as qualified for the fixed route/setup; a switch or hidden drift can impersonate curvature. An amplitude domain limit must already cover all three levels. There is no extrapolation, clipping or auto-range correction.
* The issue command rejects unknown keys, including any center report; the scorer requires the original query, reproduces the issue from it, checks the query/issue byte digests, and checks the case, reference and exact registered event. `event ≤ received ≤ score` is required on the reveal. If timing, attainment, route, unit or reporting are unqualified, there is no scored discrepancy. A wrong case/issue/reference is an error, not a contrary result. SHA-256 binds bytes; establishing that they were actually fixed at the recorded time needs an independently timestamped record. Outputs are create-new.

## Sharp support and its witnesses

Let `t=(x−xL)/(xR−xL)` and `k(t)=4t(1−t)`. Write the underlying raw response as `a + d t + η k(t)`. Here `a` is the left anchor's error-free ordinate; `d` is the right-minus-left ordinate. The actual secant gain is `d/(xR−xL)>0`. The optional bow `η` has raw units and equals the displacement from the secant **at the normalized midpoint**, even for an off-center validation standard.

For the issue, intersect the rectangle of possible error-free endpoint ordinates with the secant-gain strip. Evaluate the affine chord on this polygon, then add the registered center-error bounds. `raw_cf` is the sharp closed interval of reported values; both bounds come with simultaneously feasible anchor/error witnesses. Incompatible anchors and gain do not yield a prediction. The test is neither a probabilistic confidence band nor an estimate of noise variance.

For the reveal, `gap_cf = observed − raw_cf` (ordered lower to upper). A positive lower bound means `affine_excluded_above`; a negative upper bound means `affine_excluded_below`. If even one affine realization fits, including equality at an endpoint, the result is `affine_not_excluded`. Dividing this gap interval by `k(t)>0` yields `unrestricted_bow_cf`, the sharp unconstrained quadratic correction.

With a positive secant, monotonicity of this quadratic on the entire registered interval requires and suffices that `4|η|≤d`. Equality is admissible (zero derivative at one endpoint). For each of the three records the possible intercept is `Mi − d ti − η k(ti)`, where `Mi` is its report less its signed error band. A shared intercept exists iff every lower intercept bound is below or equal to every upper bound. These are linear inequalities in `(d,η)`; clipping by all of them and the derivative inequalities yields the exact monotone interval, or null if no such quadratic exists. Returned lower and upper witnesses include one common `a,d,η` and all three signed errors. No per-observation slope or offset is reselected. Every `*_cf` scalar uses `[negative_flag,[base-2 continued-fraction coefficients]]`.

For the distinct task of mapping new raw curve forecasts through an assumed affine monitor, see [whole-curve monitor transfer](iv_monitor_transfer.md). Neither diagnostic proves that a reference and a real device traverse the same transfer.
