# Intersecting finite acquisition apertures
Run `clotho issue-iv-discrete-peano --input QUERY.json --out NEW.json`
with the same timing, unit, report and signed error fields as the ordered
aperture issuer, changing the request schema to
`clotho.iv-discrete-peano-query.v1`. Both historical windows must be complete
at receipt and visible by issue, but can share time support. The first
centroid must be strictly before the second; every future atom must be after
issue. Use only actually achieved, positive point or finite-atom operators,
an independently qualified C² hard cap, and signed independent hard error
bands on one trace. The existing ordered-aperture issuer remains the interface
for continuous uniform boxcars; mixed overlapping continuous shapes are not
silently approximated here.

With row coefficients \(a,-(1+a),1\) that annihilate the affine signal,
the exact Peano kernel on each interval between atom times is affine.
Integrating its absolute value, splitting at interior roots, gives
the sharp curvature halfwidth times the declared cap. Affine calibration
fits both actual past means for any admissible curvature, so exact extrema
of the traceback are limited only by curvature support and the signed
report errors. When a sign switch forces a continuous second derivative to
jump, the bounds are suprema and the endpoint bits are false. A nonzero
interval of zero kernel allows a continuous transition and closed support.
A zero curvature cap always closes both endpoints. Do not treat equality at
an open bound as a compatible observation or as an attainable witness.

In a synthetic comparison use first atoms at −0.5 and 0.5 (equal weights),
second atoms at 0 and 2 (equal weights) or −1 and 1.5 (weights 1 and 4),
and a target point at 3, with unit curvature cap. The two cases have the
same means, variances and signed kernel area 7/4, but yield respective
sharp halfwidths 7/4 closed and 17/8 open. Noise is zero for this comparison.
No real-device prediction or instrument metrology is established.

## Planning a second read before acquisition
The separate `plan-iv-discrete-peano-bank` command uses schema
`clotho.iv-discrete-peano-bank-query.v1`. Provide case and signal unit,
`design_at_s`, `issue_at_s`, `bounds_known_at_s`, a
`same_cost_qualified` declaration, a hard curvature cap, a fixed
`first` action, a `target` window, and 1–32 `choices` of a second
`{id,window,receipt_by_s,error}` action. All candidates have the same
qualified report budget; ties in exact width use lexicographic ID. An
action whose guaranteed receipt is at or after issue is never selected.
The baseline uses a valid independent moment-to-point conversion
with exactly the same menu. The reported improvement compares the true
widths of the two selected actions, not their numerically different bounds.
This is design information, not signal issuance or measured latency.

For overlapping continuous uniform dwells, including positive mixtures of
points and boxcars in each acquisition, use the separate
[mixed Peano issuer](iv_mixed_aperture_peano.md). It preserves the original
operator and distinguishes exact radical endpoints from rational enclosures.

To compare a **later measurement** with this issue, bind the original
query at issuance with `--bind-query true`. See the
[delayed score workflow](iv_discrete_peano_delayed_score.md) for target
identity, receipt chronology, open endpoints and legacy-file handling.
