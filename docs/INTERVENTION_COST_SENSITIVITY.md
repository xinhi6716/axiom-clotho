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

## Paired two-stage policy mixtures

`bound_paired_two_stage_policy_cost` compares exact ex-ante mixtures of four
histories: AA, AB, BA, BB, where A is action and B is sham. Supply a closed
interval for each history's terminal mean loss, all for the same cohort,
endpoint and assessment clock. In the B-minus-A comparison between policies,
each history has coefficient equal to its difference in probability. An
uncertain history used equally by both policies cancels: it is the same
unknown, not two separate uncertain values. Bounds come from the interval
vertices with favorable or unfavorable signs. Per-action cost can be added
separately if not already part of loss.

If AB=3, BA=1, BB=2 and a separate declaration bounds AA to [2,4], repeat
versus stop after prior action ranges from −1 to +1 before action costs,
although first action after sham decreases loss by 1. This does not infer
the missing AA loss from any of the other three nor supply statistical
uncertainty, an experimental design, or an individualized treatment rule.

## Assignment, delivery, and a direct command pathway

`diagnose_assignment_delivery_contrast` reports the mean loss contrast by
assignment and the actual delivery-rate contrast, both over all attempted
units. The default does not turn those two numbers into a delivery-effect
claim. If the first stage is positive and independently specified bounds
constrain an additive direct command pathway in units of mean loss, it
shows the range of the residual contrast divided by the first stage.
Arm mixtures must refer to the same decision horizon and endpoint.
This arithmetic neither certifies exclusion or monotonicity nor accounts
for sampling variation. Do not replace assignment-based analyses with a
comparison between delivered and undelivered attempts.

## Different assignment saturation in physical blocks

`summarize_cluster_saturation_losses` compares exactly two distinct
interior assignment fractions using all attempted units, with a frozen
block size and count assigned action. Declared observed counts by status
must account for every planned attempt. Each saturation weights blocks
equally, not all units equally. Report the action-minus-sham gap at each
fraction, how loss among assigned sham units differs across fractions, and
how overall loss differs. An unchanged within-fraction gap can coexist with
worse overall loss at higher saturation.

These are observed assignment summaries, not evidence that a difference is
causal or that blocks have no spillover between them. A prospective design
should choose the physical isolation unit and endpoint first, assign the
saturation across independent blocks, randomize assignment within each
block, and quantify uncertainty using the actual randomization design.

## Same-trace verifier comparison with selectively audited endpoints

Use `bound_paired_verifier_outcomes` when two shadow verifier rules see the
same fixed read prefix and a later independent binary measurement applies
to both. Freeze attempt IDs first and retain both on-time acceptance flags
even for timeouts. Use `None` only when the endpoint is unobserved; it is not
a physical failure label. A later successful audit cannot change a timeout
into an on-time acceptance.

The false-accept rate and valid-accept rate both use all attempts, and sum
to the on-time acceptance rate. Subtracting independent per-rule intervals
is needlessly loose: unlabeled concordant attempts contribute exactly zero
to the paired contrast, and only unlabeled discordant attempts widen it.
The two contrast intervals are linked: their components sum to the fixed
overall acceptance-rate contrast, so both lower or upper endpoints need not
be jointly attainable. No missing-at-random premise is required. These are
finite-roster bounds, not confidence intervals; they do not extrapolate to
different traces or replace a randomized experiment when the verifier
changes programming pulses, read history, or the physical outcome.

## Separate extra-read evidence from the read regimen

`summarize_yoked_verifier_regimes` uses two physical arms per matched
block: sparse readout and dense readout. On the dense trace, score the
same sparse rule with extra samples masked and a second rule with the
extra samples visible. Neither score may control subsequent hardware
actions in this design; both score the same independently assessed
endpoint. Freeze both physical-unit IDs and all attempt IDs per block.
Attempts within two physical units must be equal in number; report the
mean of block rates, not a pooled cell-weighted rate.

The dense masked minus sparse contrast captures what changed when the
physical schedule changed with the verifier rule otherwise fixed.
The visible minus masked contrast is a paired comparison at the dense
schedule. A better visible rule on dense traces need not make deploying
dense reads worthwhile. Report dense visible minus sparse directly:
adding separate identification intervals needlessly treats the same
masked outcomes as independent. Unobserved endpoint labels do not remove
attempts, and no interval is a confidence bound. Use a separate
randomized deployment experiment if verifier decisions affect the writes
or reads; reserve a distinct terminal-disturbance endpoint if the
acceptance metrics do not measure that risk.

## Factor read exposure away from post-acquisition dispatch delay

Use `summarize_factorial_read_dispatch` for separately assigned sparse or
dense reads crossed with fast or delayed availability. Freeze matched
blocks of four physically isolated units, the deadline, attempted roster
and terminal assay. Delay placement is after the ADC has irrevocably
logged the result and must not change physical exposures, the terminal
assay, or time-zero. Distinguish acquisition time from availability:
an eventually correct reading cannot be used by a decision emitted
before it arrives.

Keep every attempt, whether accepted by the deadline or not. Return
equal-block held-minus-fast and dense-minus-sparse contrasts as well as
their interaction and terminal-assay contrast. That terminal contrast can
test for unexpected physical effects of dispatch; compute a separate
equivalence confidence interval from the assignment design if required.
Do not infer no physical effect from a nonsignificant point comparison.
Arithmetic bounds for unobserved labels are not sampling confidence
intervals and do not establish that dispatch was independent.

## Exact independent pair randomization

`exact_matched_assignment_test` uses the assignment actually made to
physical units. Freeze the pairs and attempted denominator before random
assignment; independently flip a fair A/B label within each pair. Then
compare the mean within-pair difference in observed fully adjudicated
binary event rates. Equal pair weights are distinct from pooled event
counts. Keep ties in each reference tail; repeated reads and zero-difference
pairs cannot increase evidence as if they were randomized independent units.

The reference fixes each unit's endpoint under Fisher's sharp null and is
not valid for incomplete assays, adaptive removal of pairs, unequal or
restricted allocation, interference, or an average-effect confidence
interval. The function checks caller-supplied counts and roster only.
