# Whole-owner worst-case two-arm blend

```sh
clotho fit-iv-owner-robust-blend --input examples/iv_owner_robust_blend/train.json --out FIT.json
clotho predict-iv-owner-robust-blend --artifact FIT.json --input examples/iv_owner_robust_blend/query.json --out NEW.json
```

Fit one continuous convex weight w on the first precomputed native predictor.
Each training row is [arm A, arm B, observed]. Use complete predeclared owners
and paired owner-disjoint predictions on training only. Both arms must use
the same issue information and target in matching units. The flags record
the caller's qualification, not automatic proof of upstream provenance.
The fitter does not train or load the underlying arms. Inference uses
their two unlabeled outputs, frozen arm IDs and issue contract; FIT contains
a coefficient and training summaries, neither original rows nor labels.
Inputs are exact decoded binary64 values; outputs include canonical binary
continued fractions and outward binary64 brackets at prediction.

Minimize the maximum among owner mean absolute errors, not the pooled row
mean or owner-balanced average. Within the sign partition of affine residuals
every owner loss is an affine line. A minimum of the upper envelope occurs
at a partition endpoint or an intersection; evaluate all of them exactly.
The argmin is a closed interval by convexity; use its midpoint if it is
not unique. Endpoint weights 1 and 0 are same-input fixed-arm controls.

In the included synthetic example, the owner losses are 1−w and 3w,
so worst-owner fitting picks w=1/4 and worst loss 3/4. Equal-owner mean
instead picks 0 (worst loss 1); row pooling picks 1 (worst loss 3).
Neither the training summary nor this counterexample guarantees a
future device improvement or interval calibration. This small exact
solver caps training at 12 owners and 192 precomputed rows.
