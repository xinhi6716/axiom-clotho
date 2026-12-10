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
