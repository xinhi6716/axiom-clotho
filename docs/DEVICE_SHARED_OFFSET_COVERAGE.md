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

### Two epochs with a documented hard linkage

For exactly two epochs, you can additionally require that their additive
offsets differ by at most a fixed nonnegative amount. Use
`--joint-epochs --links links.csv --links-sha256 SHA256` with the normal
epoch manifest and its digest. Freeze the link independently of the test
readings. Its CSV has header `epoch_a,epoch_b,max_difference` and a single
row naming the two different roster epochs (either order). The finite decimal
bound is in the same units as the offsets. A correlation or uncertainty
standard deviation is not this sort of deterministic cap. Use a traceable
reference measurement protocol and consider the Cartesian result when a
hard cap is not defensible.

Both complete-device coverage extrema respect the joint band
`|offset_a - offset_b| <= max_difference`; an infeasible joint support is
an error. The audit keeps each physical device intact, also supports the
optional symmetric slot residual limits, and reports exact attainable
offset pairs. It separately returns `cartesian_coverage_bounds_exact`
from the same domains with the linkage removed. The bounded traversal
checks every singleton knot or open cell pair and computes a feasible
rational witness within that pair rather than assuming its midpoint obeys
the cap. Each sweep fails closed if its work count, cells × (2 + number of
active box-coordinate checks per cell), exceeds the existing work cap. This mode does
not model more than two linked epochs or infer the linkage.

## Device IDs at the extremizing offsets

Add `--witness-devices` to include the sorted frozen-roster device IDs counted
at each exact offset witness. For separate epochs the lists appear inside
each epoch result; joint modes list each intact device at most once, even
if it has slots in both epochs. With bounded residuals the lower list counts
devices whose complete coverage is guaranteed at the lower witness, and the
upper list counts devices whose complete coverage is possible at the upper
witness. These witness-specific lists do not identify a single device set that
works at every allowed offset, and are not a separate list of residual values.

### Scalar offsets from reference certificates

With the existing scalar `--offset-low` and `--offset-high` outer bounds, add
`--references certificates.csv --references-sha256 SHA256 --max-invalid K`.
Each independently identified certificate is a closed interval for the shared
additive offset in the same units. The certificate file header is
`reference,offset_lower,offset_upper`. The physical assumption is that at
most `K` certificates can be invalid; this is not a binomial model and the
tool does not infer the allowance from the test outcomes. Record the file
digest and allowance externally before observing outcomes. Duplicated row
identities are not allowed; distinct names alone do not establish independent
physical failure modes.

The report keeps `offset_domain_exact` as the supplied outer interval and
adds `offset_support_exact` for all feasible components, including isolated
points. Both endpoints and intervening open cells *within* the support are
checked. A convex hull can admit offsets no valid certificate assignment
allows; checking only endpoints can miss a lower count between two knots.
An empty support is an error, not a zero-coverage result. This option is
scalar only, and composes with the existing frozen per-slot residual limits.

Add `--grouped-fault-units` when several certificate rows can share one
physical failure mechanism. The pinned header is then
`reference,failure_unit,offset_lower,offset_upper`. A unit passes only if all
its member certificates pass at the same offset, so contradictory members
consume one failure for every offset rather than disappearing. The allowance
counts distinct failure-unit IDs, not rows. This mode reports
`max_invalid_failure_units`, `failure_unit_count`, and
`internally_inconsistent_failure_unit_count` and is available only in the
scalar mode. Freeze the unit assignments from physical evidence, not from
the held results.

Coverage is a discontinuous device count. Unlike a continuous paired loss,
closed breakpoint evaluations are insufficient: the algorithm evaluates both
points and open cells, retaining singleton support and excluding gaps.

### Sensitivity across all reference budgets

In scalar mode, use `--all-reference-budgets` instead of `--max-invalid`
with the same frozen reference digest. It reports exact guaranteed and
possible device counts and their attainable offset witnesses for every
budget, plus the smallest feasible budget. Grouped mode counts an internally
contradictory unit as one unavoidable failure. Empty rows have no coverage
bounds. Closed knots and the open cells between them are checked separately:
device coverage can drop strictly between two knots without changing their counts.
The `witness_fault_counts` pair is in lower/upper bound order. Each offset
witness minimizes rejected certificates (or physical failure units) among
offsets attaining its bound, breaking remaining ties by the first swept
representative. Its count is therefore also the smallest budget at which the
same bound value is attainable, which can be lower than the row's allowance.
The two witnesses need not be the same offset. Use a fixed budget with
`--witness-devices` to audit device identities; the profile does not list
identities and its output still grows linearly with budgets.
