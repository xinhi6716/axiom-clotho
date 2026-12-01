# Paired MAE with one common offset and signed measurement loadings

Use this sensitivity check when an independently justified measurement model
is `target = reading + offset_loading * offset`, with one common scalar
offset in a closed range. The roster contains
`device,slot,prediction_a,prediction_b,offset_loading`. Freeze and record its
SHA-256 before inspecting outcomes. A separate `device,slot,reading` CSV
must have exactly one finite reading for every planned key. Loadings can be
negative, zero or positive, and must be supplied; the tool never fits them
from held outcomes. Products of loading and offset must have reading units.

```sh
python tools/paired_affine_offset_mae.py roster.csv readings.csv \
  --roster-sha256 YOUR_RECORDED_SHA256 --offset-low -1 --offset-high 1 --margin 0
```

The common-offset interval is exact: each paired absolute-loss difference is
piecewise affine with breakpoints at the two predicted values on the corrected
reading scale. The algorithm sweeps the finite breakpoints and returns the
smallest offset attaining each extremum. Slot weights are equal within each
device; all devices have equal weight. The independently attainable marginal
box is also emitted using the same frozen predictions and weights, without
imposing a common offset. Neither is a confidence interval or a fitted
calibration estimate. A decision requires the full bound strictly beyond
the declared margin.

For three equally weighted devices with slots `(A,B,reading,loading)` of
`(0,8,4,1)`, `(8,0,4,1)`, and `(0,3,0,0)`, a shared offset in `[-1,1]`
implies paired contrast exactly -1; the marginal box is `[-7/3,1/3]`.
Changing only the second loading to -1 leaves every marginal interval
unchanged but also makes the shared-offset decision ambiguous. A narrower
result is trustworthy only when external evidence supports the signed
loadings, the common measurement linkage, and its offset range. Missing
readings, additional noise, or independently drifting epochs require
another analysis.
