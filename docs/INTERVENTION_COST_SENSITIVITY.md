# Selective intervention cost sensitivity

If a controller only acts on low-margin devices, its expected benefit depends on
how much of the intervention's total benefit actually occurs in those devices.
Baseline error risk or a pooled treatment effect alone does not settle this.

`groupbench.metrics.bound_monotone_selective_cost` works with one
fixed finite cohort, an a priori selected subset, one binary endpoint,
and exact action/failure costs. Only supply a pooled prevented count if it
describes the same cohort and endpoint. The calculation assumes no device's
failure is caused by the intervention and no device is affected by intervening
on others. Shared circuit resources may violate the latter assumption.

If there are `p` pooled preventions and `s` selected and `u` unselected baseline
failures, selected preventions range from `max(0,p-u)` to `min(p,s)`. Each extreme
is achievable by an allocation of prevented failures. The paired per-device
cost difference versus never acting is (actions × cost − prevented × failure
cost) divided by cohort size. A blind same-budget comparison is an expectation
over uniform choice of the fixed number of acted-on devices, not an observed
policy result. Neither a fitted propensity nor a risk score supplies the pooled
input or verifies the assumptions. The diagnostic does not estimate a causal
effect, provide confidence bounds, or establish a deployment claim.

## When action can cause failures

Use `bound_signed_selective_cost` when harm cannot be ruled out and the pooled
number is **net** preventions (gross prevented minus failures induced). With
one fixed cohort, subgroup net prevention can be negative, but is no lower
than minus its baseline successes or higher than its baseline failures. For
a candidate selected net number `x` and blanket net count `p`, the smallest
number of induced failures consistent with those subgroups is
`max(0,-x) + max(0,x-p)`. An independently established cap on induced
failures narrows the interval. A zero cap recovers the monotone result.

For example, consider 32 devices, eight selected, six selected and three
unselected baseline failures, a blanket net of four prevented failures, and
one-quarter action cost per unit failure loss. With no harm cap, selective
net prevention is 1–6 and total per-device cost is 5/32–10/32, against 9/32
for doing nothing. Zero induced failures yields 7/32–10/32. These are exact
finite-cohort sensitivities, not estimates from randomized trial data.
