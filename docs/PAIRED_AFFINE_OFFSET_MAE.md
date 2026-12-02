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
readings require a different tool; for independent epochs see below.

## Optional independently bounded residuals

For `target = reading + offset_loading * offset + residual`, add a
`residual_bound` column after `offset_loading` in the **frozen** roster and
pass `--bounded-residuals`. Every row then requires a finite nonnegative
bound, expressed in target units, on the absolute residual. The admissible
set contains every combination of residuals within their row bounds at a
fixed offset. This does not mean probabilistic independence. A standard
deviation or percentile is not a hard bound.

At each offset a row's paired loss is monotone in its target, so endpoint
residuals minimize or maximize it independently. The tool sweeps the two
resulting affine-loss profiles separately. Witness offsets are for the
respective extremizing residual choices, not generally for the zero-residual
readings. The marginal box allows different offsets per slot as well.

In the example above, permitting residuals of magnitude 1 on the first two
slots (0 on the third) changes the shared interval from `[-1,-1]` to
`[-7/3,1/3]`, without changing predictions, nominal readings, or loadings.
All-zero residual bounds recover the original calculation. Do not enable
this option without externally justified bounds; common residual factors
or missing readouts require other models.

## Optional independent offset domains by calibration epoch

Replace both global offset arguments with `--epochs epochs.csv` and
`--epochs-sha256 YOUR_RECORDED_EPOCH_SHA256`. The manifest must have the
header `device,slot,epoch,offset_lower,offset_upper`, exactly one row for
every planned key, and one consistent closed range per epoch. Freeze the
manifest separately from the prediction roster; neither may be selected in
response to held readings.

An offset is shared within each epoch; different epoch offsets can take
any combination in their declared ranges. The contrast is additive across
slots at fixed weights, so its extrema are sums of the epoch contributions'
extrema. Devices may appear in multiple epochs and retain one overall
device weight across all slots. The two reported witness columns give
feasible *vectors* of epoch offsets (all lower or all upper witnesses
together), optionally with allowed per-slot residuals. This additivity
does not apply to whole-device coverage counts when a device spans epochs,
nor when epoch offsets have joint constraints.

### Two linked epoch offsets

With exactly two epochs, `--max-epoch-difference D` additionally constrains
`|offset_epoch_1 - offset_epoch_2| <= D`. This hard bound must come from
independent reference evidence, not a fitted correlation or held outcomes.
The audit considers the extrema at feasible vertices of the profile's
clipped knot rectangles. It evaluates vertices **on diagonal band edges**
between knots directly. For grid vertices, two sliding monotone queues keep
the exact best y-knot for each x-knot and objective, without enumerating
knot pairs. After knot sorting, the queue pass is linear. It rejects an
empty domain or a conservative linear candidate count above 250,000;
it does not approximate or silently revert to the unconstrained domain. Epoch witness vectors are joint and attainable;
ties pick the lexicographically smallest offset vector in sorted epoch order.
Marginal-box output remains a conservative unlinked comparison, even if the
difference constraint contracts the true marginal ranges. Leave this option
off when the relationship is unknown.

### Freeze the link for reproducible audits

Instead of passing a numeric difference, record the SHA-256 of a separate
link manifest alongside the roster and epoch manifests. Use the same link
file in the [whole-device coverage audit](../tools/audit_device_shared_offset.py)
when both analyses use the same independently justified hard bound. The
manifest has header `epoch_a,epoch_b,max_difference` and exactly one row,
naming the two distinct frozen epochs (in either order).

```sh
python tools/paired_affine_offset_mae.py roster.csv readings.csv \
  --roster-sha256 YOUR_RECORDED_ROSTER_SHA256 \
  --epochs epochs.csv --epochs-sha256 YOUR_RECORDED_EPOCH_SHA256 \
  --links links.csv --links-sha256 YOUR_RECORDED_LINK_SHA256
```

The report records the link digest and the two epoch names as listed in
the file. Do not pass `--max-epoch-difference` together with `--links`.
The digest binds the bytes to the audit; it does not establish that the
bound is physically justified.

### Sensitivity to the certificate fault budget

Use `--all-reference-budgets` instead of `--max-invalid` with the same
pinned scalar reference manifest. The JSON profile runs from zero to
all certificate rows invalid. It identifies the smallest feasible
budget separately: an empty support makes no directional claim.
Each feasible budget reports exact bounds, strict-margin decision, and
attainable witnesses (smallest offset on ties). These are sensitivity
results, not a rule for choosing an acceptable budget after scoring.
A certificate row is the default fault unit. Supply `--grouped-fault-units`
with the grouped frozen manifest to count physical units in either fixed
or all-budget mode. All certificates in a unit must agree at the offset;
internally contradictory units consume one failure at every offset.
Duplicating correlated reference rows must not make one unit count twice.

The profile scans reference and loss knots once and records the exact
number of excluded rows at each candidate. Where a continuous affine
loss changes linearly between knots, an admissible open cell's endpoints
are also admissible: the reference intervals are closed. Prefix extrema
then give every larger budget without solving it again. This argument
does not extend to discontinuous device coverage.

In the all-budget profile, each feasible row's
`bound_attaining_offset_endpoints_exact` reports two pairs, in lower-bound
then upper-bound order. Each pair gives the smallest and largest admissible
offset attaining that bound, with residuals chosen in the corresponding
direction when applicable. Equal endpoints mean the bound pins one offset;
different endpoints show the bound alone does not identify the offset. Only
the two endpoints are certified: offsets in between may be inadmissible or
may not attain the bound. The existing `witness_offsets_exact` continues to
report the smallest attaining offset for each bound. Infeasible rows have no
attainment fields.
