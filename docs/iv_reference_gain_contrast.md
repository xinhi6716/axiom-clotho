# Test a signed contrast against independently calibrated reference gain

`clotho audit-iv-reference-gain-contrast --input MEASURED_BANDS.json --out NEW.json`

This post-acquisition audit evaluates the signed direct device difference D
after subtracting gR, the measured reference difference R transferred by a
single independently calibrated positive gain g. D and R must be in matched
units. Keep all four quantities separate: an uncanceled offset, signal-plane
mismatch, different delay, or a changed reference response invalidates this
model. It does not issue a measurement procedure or certify device memory.

```json
{
  "schema": "clotho.iv-reference-gain-contrast-query.v1",
  "same_transfer_qualified": true,
  "joint_hard_bands_qualified": true,
  "device_difference": [1, 1],
  "reference_difference": [1, 1],
  "gain_prior": [0.5, 2],
  "nominal_gain": 0.875,
  "standards": [{"stimulus":[8, 8], "response":[7, 9]}]
}
```

Each standard represents an independently supplied interval for known positive
stimulus s and a simultaneous nonnegative response v, linked by v=gs.
No unmodeled intercept is admitted. An eligible latent stimulus may vary by
standard within its hard interval. This gives the exact allowable interval
[v_lo/s_hi,v_hi/s_lo]. Intersect all such intervals with the prior.
If standards share extra restrictions, the solver uses only the stated
Cartesian outer box; the result is exact for that box, not the possibly
narrower physical set. Qualification booleans are external attestations,
not inferred by comparing fitted and measured values.

Multiply the hard R band by the common gain interval, including all signed
endpoint combinations, then subtract it from D. Bands are closed and the
reported extrema are exact for the supplied box model. Numeric inputs mean
the exact finite binary64 values. Numeric outputs use signed continued
fractions: arrays of a negative bit and unsigned binary quotient strings.
Positive or negative directions require strict separation from zero. The
nominal prior point is always compared even when outside the narrowed gain
interval, with its support flag false. It cannot certify direction.

The example's nominal result is +1/8, but the corrected interval is
[−1/8,1/8]. Even though the nominal gain remains feasible, its conclusion
does not survive the other admissible gains. No raw bench result or
diagnosis is implied. Lack of qualified records or inconsistent calibration
returns HOLD without a numerical claim. Malformed qualified input is rejected.
