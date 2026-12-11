# Affine transfer of a fitted full I–V Ridge curve

Use `lift-iv-complete-grid-affine-plane --artifact MODEL.json --input QUERY.json --out NEW.json`
with the model made by `fit-iv-complete-grid-ridge`. No training rows are needed
at inference. The query follows the gain-line command with two additions:
`zero_band: [low, high]` in the selected feature's units and
`independently_qualified_common_gain_zero: true`. Use the query schema
`clotho.iv-complete-grid-affine-plane-query.v1`. The gain certificate tick
now applies to the qualified joint rectangle and must precede issue. This
command does not establish the physical transfer from those inputs.

The chosen visible input $r$ is replaced symbolically by $gr+z$.
Other inputs stay fixed. Each knot returns $A_k+B_k g+C_k z$; positive
$g$ and signed $z$ are the same throughout the complete curve, including
different branches at the same voltage. `corners_in_gain_zero_order_cf`
are exact continued-fraction values in $(g_-,z_-),(g_-,z_+),(g_+,z_-),(g_+,z_+)$
order. The four corner curves and their common convex combinations are
realizable in this hard rectangle, but combining independently chosen knot
projections need not be. Outward binary64 projections are for display.

For a single corrected feature, the image is generally a line segment in
curve space even though there are two transfer parameters. A zero visible
reading erases the gain loading but need not erase the zero loading. This
is not a fitted new-lot confidence interval or a calibration of the held
waveform. Do not submit a free cross-product rectangle when the physical
law only supports a linked gain/zero set.
