# Paired affine MAE with multiple calibration references

When the calibration offset is scalar, pass `--references FILE
--references-sha256 SHA --max-invalid K` along with the usual frozen
roster and independently justified hard scalar limits `--offset-low`
and `--offset-high`. Do not combine the mode with epoch assignments or
epoch linkage. The reference CSV is the same manifest accepted by
`tools/audit_calibration_reference_support.py`.

If no more than K reference certificates can fail, a candidate offset
must belong to at least N−K of the N closed certified intervals. Overlap
from repeated or shared-failure measurements is not independent evidence
for the fault cap. Do not choose K using the observed comparison outcome.
The program verifies the manifest bytes and audits the stated assumption;
it cannot verify the physical calibration or establish K from data.

The audit evaluates both extrema over the exact closed-component union,
never the gaps. For each one-sided profile it needs only the component
endpoints and the piecewise-linear loss knots within those components.
Ties pick the smallest feasible offset. Empty support rejects the audit.
The optional slotwise residual policy is unchanged: each slot can attain
its most favorable endpoint for each separate bound given the offset.
Equal-device weighting and complete-roster checks are unchanged.

`offset_domain_exact` remains the declared hard domain; the new
`offset_support_components_exact` gives the feasible union. The
`common_offset_bounds_exact` and its decision use the union.
`offset_hull_bounds_exact` and its decision use the filled convex hull
of that union as a conservative diagnostic. The marginal box comparator
relaxes the common offset to independent slot completions, so it may
be looser still. Without reference flags the scalar report is unchanged.
