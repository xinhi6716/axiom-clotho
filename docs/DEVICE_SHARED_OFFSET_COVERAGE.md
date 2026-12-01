# Whole-device coverage with a shared calibration offset

Use this sensitivity audit when all exact instrument readings share **one**
unknown additive correction `delta` in a closed interval established
independently of the tested outcomes. The true target is `reading + delta`.
All readings, predictions, the common offset range, and the fixed prediction
radius must use the same units. The tool neither estimates the offset nor
establishes that the instrument obeys this model.

The frozen roster CSV has `device,slot,prediction`; save its SHA-256 before
inspecting readings. The readings CSV must contain `device,slot,reading`, with
one finite reading for every planned key and no extra or duplicated keys.
Missing or censored readings are not modeled by this command; do not replace
them with zero or remove the affected device.

```sh
python tools/audit_device_shared_offset.py roster.csv readings.csv \
  --roster-sha256 YOUR_RECORDED_SHA256 --radius 1 \
  --offset-low 0 --offset-high 2
```

An individual slot is covered when the offset belongs to
`[prediction - reading - radius, prediction - reading + radius]`.
Intersect these closed intervals and the declared offset range for each device.
The command sweeps every boundary and every intervening open cell, reporting
the exact minimum and maximum fraction of **whole devices** covered, plus a
feasible witness offset for each. The witnesses can differ. A shared endpoint
counts for both devices; a device with an empty intersection never covers.

For invented devices with predictions 0 and 2, readings 0 and 0, radius 1, and
offsets from 0 through 2, individual independent ranges would yield [0,1].
The common-offset audit gives [1/2,1]. Neither device is covered at every
offset, but at least one is covered across the entire domain. With radius 0.5,
the shared-offset range is [0,1/2], while separate readings could make both
devices cover. These are identification bounds on a fixed roster, not a
confidence interval, future-device coverage guarantee, or evidence of actual
common drift. Separate gains, device-specific offsets, and additional noise
require a different model, not a narrower offset interval.

## Separate acquisition epochs

When distinct calibration references support separate offsets, replace both
`--offset-low` and `--offset-high` with
`--epochs epochs.csv --epochs-sha256 FROZEN_EPOCH_MANIFEST_SHA256`. The manifest
header is `device,slot,epoch,offset_lower,offset_upper`. It must enumerate every
frozen roster key once, repeat the same exact numeric bounds for all slots of
an epoch, and place every slot of a device in one epoch. A device that spans
epochs is rejected; treating its parts as separate devices would change the
estimand. Freeze the manifest and its hash before examining outcomes.

The feasible offsets must form a Cartesian product of the declared closed
ranges: there is no equality, common systematic term, or other constraint
tying them together. This is a statement about possible offsets, not about
statistical independence. The audit sums the minimum and maximum covered
device counts across disjoint epoch rosters, then divides by the original
total number of devices. The two ordered witnesses per epoch attain the
overall minimum and maximum, respectively, when combined into offset vectors.
With radius 0.5 and the two devices in the example above, the upper bound
changes from 1/2 to 1 only if each device belongs to a different epoch and the
separate offsets truly can vary across their full ranges.

## Bounded slot residuals

In either offset mode, optionally add `--residuals residuals.csv
--residuals-sha256 YOUR_RECORDED_SHA256`. The exact CSV header is
`device,slot,residual_limit`. Include every frozen slot exactly once, including
explicit zeros, and freeze the exact bytes independently of the scored readings.
Limits must be finite nonnegative decimals, in the reading units. This models
`target = reading + offset + residual`, with each residual in its symmetric
closed interval. The allowed joint residuals are the Cartesian product of those
intervals conditional on the offsets; this is not probabilistic independence.
A standard deviation or percentile is not a hard bound.

At any given offset, a slot is guaranteed covered within radius
`radius - residual_limit` (empty if negative) and possibly covered within
`radius + residual_limit`. Intersect the corresponding bands separately for
each whole device. Minimizing the guaranteed count and maximizing the possible
count over allowed offsets gives sharp bounds: residual coordinates for
distinct slots may be chosen separately. The reported witness offsets attain
the bounds with some permitted choice of residuals, not with every residual.
Default per-epoch mode still requires each device to belong to a single epoch and
assumes a Cartesian product of the epoch offset ranges.

For predictions 0 and 2 (two one-slot devices), readings 0 and 0, offset
in [0,2], and radius 1, zero residuals yield [1/2,1]. Limits of 0.5 widen
that to [0,1]: at offset 1, residuals +0.5 and -0.5 miss both bands, while
two zero residuals hit their closed boundaries.

## Intact devices spanning multiple epochs

Add `--joint-epochs` to the frozen epoch-manifest command to allow a physical
device to span epochs without splitting its slots or changing the denominator.
The default still rejects such devices. The same Cartesian feasibility model
for the closed epoch ranges is required. Shared drift or constraints linking
epoch offsets are not covered by this option.

Each device covers when its epoch offsets jointly fall into a closed box,
formed by intersecting that device's slot bands within each epoch. Optional
bounded residuals produce separate guaranteed and possible boxes; their
Cartesian feasibility assumptions are unchanged. The audit partitions the
axes into components coupled by nontrivial box constraints, then evaluates
every product of closed endpoints and representatives of intervening open
cells within each component. It returns two complete witness vectors in
`witness_offsets_exact` and the ranges in `offset_domains_exact`, not
per-epoch device results. The exact search rejects rather than approximates
if its work estimate exceeds one million coordinate or interval checks per
sweep. Large coupled components can exceed that limit even with few devices.

For two devices observed in both epochs, readings zero, radius zero and
offsets in [-1,1] per epoch, predictions (-1,+1) for one device and (+1,-1)
for the other give exact coverage [0,1/2]. Each device can be covered alone,
but the two required offset vectors cannot hold simultaneously.
