# Joint held-owner calibration and forecast-directed report codes

## One score per physical owner

`fit-iv-joint-forecast-calibration --input query.json --out artifact.json`
takes schema `clotho.iv-joint-forecast-calibration-query.v1`. The `spec`
contains `protocol_id,rate_scale,endpoint_scale,coverage:[numerator,denominator],
available_at,evidence_qualified`. Supply disjoint `design_owners`,
`calibration_roster` pairs of owner and episode ID, and `held_owners`.
The `episodes` array contains exactly one row per calibration roster entry:
`owner,episode,base_rate,required_rate,right_band:[lo,hi],observed_right`.
The supplied qualification must account for physical identity, outcome-free
base rate and right predictions, fixed scales, the same deployed scoring
operator, predeclared episodes, and comparable independent held owners.

For an episode, compute the amount by which the required rate exceeds the
base rate (at least zero) and by which the right response is outside the
base band (at least zero). Divide the amounts by the fixed rate and endpoint
scales. Take the maximum across the two quantities and all episodes of each
owner. No repeat on one owner is an additional rank vote. With G calibration
owners, choose the order statistic at ceil((G+1) × coverage), or abstain if
the rank exceeds G. The artifact retains owner rosters, not per-episode
measurements, IDs, or scores. `cutoffs_cf` is joint, rate alone, then right
alone. Terms of the nonnegative continued fraction are binary strings.
`covered` counts training-independent calibration owners meeting each
separate limit, both separate limits at once, and the joint limit,
respectively. These calibration counts are diagnostic, not held coverage.

Why not fit two independent 90% cutoffs? The two sets of covered owners
can differ: each limit can cover 18 of 20 while their intersection covers
only 16. A joint score calibrates the intersection. It can cost width.
The 20-owner example is synthetic and does not certify an instrument,
conditional subgroup coverage, or performance on unseen wafers.

## As-of application

`plan-iv-calibrated-forecast --calibration artifact.json --input query.json
--out plan.json` takes schema `clotho.iv-calibrated-forecast-query.v1`,
`protocol_id`, `owner_id`, `base_rate_available_at_s`,
`owner_protocol_qualified`, and `future` (the [native future point
query](RUST_FUTURE_POINT_AND_CODES.md)). A calibrated forecast requires
the artifact, base rate and external right band to be available at
planning, not recovered from the future response. The same frozen prefix,
probe and times are used for the nominal comparison. The artifact widens
the base rate by joint cutoff times rate scale, and symmetrically expands
the base right band using endpoint scale. Conversion to binary64 rounds
outward, never to the nearest narrower enclosure.

`issue-iv-calibrated-forecast --calibration artifact.json --prediction plan.json
--input packet.json --out issued.json` inspects only the qualified registered
as-of receipt. Use schema `clotho.iv-calibrated-forecast-receipt.v1`, exact
`plan_sha256`, and the same `receipt` object (or null) as the future point
command. Plan binds the exact artifact bytes; this is consistency binding,
not authenticated instrument or training provenance.

Importantly, the maximum observed secant between sparse samples is not
an upper bound on a continuous-time rate. To claim continuous support,
require separately defensible measurement or physics for the between-sample
model and valid calibration labels at the matching operator. No nominal
conditional or per-owner coverage follows from generic exchangeability,
and informative missingness invalidates the stated as-of model.

## The same bits, a different target

`plan-iv-forecast-adc-threshold` compares optimal cut placement with equal
bins on the noiseless deficit span after the same midpoint correction, for a specified normalized pinned
future-target model. The synthetic reference is z(2)=2, allowed slope
|z′|≤1, independent right pin z(4)=3, target z(3). The probe is at 2+s and
reports the prefix deficit with declared additive hard error. At s=3/4,
noise ±1/16 and two bins, uniform coding can leave the full width 1;
the forecast-aware threshold gives 13/16, while the continuous read under
the same error gives 5/8. An uncertain delivery never guarantees a gain.
These widths use the declared normalized geometry, not a claim about
arbitrary analog waveforms.

`design-iv-shared-nuisance-adc` instead compares complete finite codebooks
when the same analog nuisance enters every row before computing their
codes. Per-row residual errors remain independent in the declared hard
relation. A negative sensitivity reverses the nuisance endpoints for
marginal reachability; a positive one does not. A sufficient per-row
code union is necessary to issue, but a candidate joint code tuple still
requires one common physical path and one common nuisance value. The
independent-offset comparator uses the same codes, replacing only this
shared analog state by separate row-wise offsets.
