# Fit an owner-robust blend when training truth is only bounded

`clotho fit-iv-owner-banded-blend --input examples/iv_owner_banded_blend/train.json --out FIT.json`.
Infer with the existing `predict-iv-owner-robust-blend --artifact FIT.json
--input examples/iv_owner_robust_blend/query.json --out NEW.json`.

Rows are [arm A, arm B, hard truth lower, hard truth upper]. All are
in the same target units. Only complete predeclared training owners
with owner-disjoint precomputed arm predictions on the same issue
information may train this model. Independent bounded truth here
means a Cartesian attainable set, not statistical independence.
If endpoints are coupled across rows this algorithm can be conservative,
and cannot claim the extrema attainable under the coupled law.

For a fixed weight and interval [l,h], the worst absolute error is
|prediction−(l+h)/2|+(h−l)/2. The same sign-partition and upper-envelope
solver as point-truth fitting therefore minimizes the largest complete
owner mean over all w in [0,1]. The owner-specific constant is the
mean interval half-width. This midpoint and radius are computed
with exact arithmetic; nothing is converted to a synthetic label in a
floating-point file. The diagnostic midpoint-only control learns from
the same nominal centers, ignores radii while fitting, and is then scored
against the same hard truth support. No actual held outcome is consumed
by inference; the reported weights and aggregate diagnostics are not a
data confidentiality guarantee or probabilistic interval.

With owner losses (1−w)+1/2 and 3w, the hard optimum is w=3/8 and worst
MAE 9/8 in the synthetic example. Midpoint-only takes w=1/4 and suffers
worst MAE 5/4. At zero radius the documented point-truth fitter agrees.
