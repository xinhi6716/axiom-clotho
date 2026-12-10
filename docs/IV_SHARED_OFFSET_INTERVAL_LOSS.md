# How much can one common calibration error change the forecast ranking?

Given two *preissued* central interval forecasts for each registered device, compare their scores under a finite, explicitly qualified shared error model. The later qualified record supplies an anchor aᵢ; the physical truth for every i is yᵢ = aᵢ + wᵢ b. The signed loadings wᵢ, a single dimensionless offset range [b₀,b₁], feature digests, forecasts and common nominal miscoverage α are fixed in the external plan **before** acquisition. The anchors and wᵢ are in the declared output unit. Do not apply the common model to independent drift or reset paths: the narrowing could then be spurious.

On the supplied **synthetic** fixtures, run from the repository root with a built CLI:
```sh
E=examples/shared-offset-interval-loss
clotho score-iv-shared-offset-interval-loss --plan "$E/synthetic-plan.json" --seal "$E/synthetic-seal.json" --held "$E/synthetic-held.json" --receipt "$E/synthetic-receipt.json" --out NEW.json
```

## Meaning of the two bounds

The score is S([l,u],y)=u−l+(2/α) max(l−y,y−u,0). Positive advantage means *baseline loss minus candidate loss* is positive. First average within each registered group, then average the group means. The method reports the range of that same aggregate over one common b. Each row's score difference changes slope only where aᵢ+wᵢ b meets an endpoint of either prediction. Hence the full sum is continuous piecewise linear and its extrema are attained by at least one endpoint of the offset range or one in-range kink. Zero and negative loadings, repeated kinks, and singletons are included. The reported minimum and maximum each carry one complete compatible truth vector; ties choose the smallest b. Exact outputs are signed continued fractions in the repository's binary-quotient format.

The independent comparator instead allows a separate bᵢ in the **same range** for every row, but both predictions for a given row still score on the same yᵢ. It computes each row's true extrema at its own breakpoints, then group-averages them. This is an exact product-model control, not a calibrated probability interval. Sharpness requires that the complete declared common model or product model be attainable, respectively. Neither comparison is a population-level model win or a guarantee of predictive coverage.

The two public example rows swap [−2,−1] and [1,2], have α=1/2, zero anchors and identical loadings of +1. As the common b ranges from −2 to +2, the rows' advantages cancel *at every b*: the coupled range is [0,0], while the product range is [−12,12]. With row two's loading changed to −1, the advantage instead spans [−12,12] **even for one common b**. A separate unequal-group signed-loading regression has product range [−4,8] but coupled range [1,4]; the minimizing b=−1 is strictly interior to [−2,2], so endpoint-only checks miss it.

## Evidence contract

The 1–64 registered rows each represent one distinct physical device and carry a stable group, unique slot ID, and preregistered digest for their shared feature input. Any positive α<1 is legal; all rational pairs are [signed numerator, positive denominator]. The names and bytes of the two files alone do not timestamp a run: the plan seal and the later independent held-data receipt must be supplied externally, on the same clock. Their SHA-256 digests cover exact raw bytes, including whitespace. Authors should **not** self-seal or edit missing evidence in real evaluation. The public example receipts are demonstration fixtures, not independent lab witness records.

Law registration and feature readiness must both strictly precede issue, and issue must strictly precede every target window. Actual acquisition must fall in its own window; acquisition ≤ availability ≤ receipt. The command accepts reordered held rows by ID but will not average an incomplete or unqualified roster, treat missing truth as a perfect tie, or replace a shared b with per-row fitted errors. Wrong chronology, unqualified route or a missing anchor yields HOLD with the original registered denominator and zero scored. Digest drift, malformed active inputs and unknown fields are refused without output; existing files are never overwritten. Use the separate paired-forecast-loss tool if missing truths really should range independently over the real line.

The [two-coordinate shared-plane score](IV_SHARED_PLANE_INTERVAL_LOSS.md) adds a positive gain plus signed offset; interior line intersections matter even if no boundary point favors the candidate.
