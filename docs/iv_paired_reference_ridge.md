# Point forecasting from matched histories and a calibrated reference

Predict the signed terminal **report in amperes** at the third registered delay
of H2. The older history H1 has completed; the first two H2 reports have
arrived. All arms get exactly these five raw numbers and the same locked
protocol. This is not a pre-fabrication prediction, a new stimulus, a measured
device effect, or an interval. It does not establish matching or calibration.

```sh
clotho fit-iv-paired-reference-ridge \
  --input examples/paired-reference-ridge/synthetic-train.json --out model.json
clotho predict-iv-paired-reference-ridge --artifact model.json \
  --input examples/paired-reference-ridge/synthetic-query.json --out issued.json
```

For phase delays `t0 < t1 < t2` freeze three additive **H2 minus H1** fixture
differences `c0,c1,c2` from an independent reference before acquiring H1.
Set them to zero only if the matched common-fixture assumption supports that.
Let `dj = H2j − H1j − cj` at j=0,1, and
`w = (t2−t1)/(t1−t0)`. The physical comparator

    b = H1₂ + c₂ + d₁ + w (d₁ − d₀)

extends the **difference**, not the raw H1 or H2 signal. The learned hybrid
fits ordinary Ridge to `H2₂ − b` and adds its signed prediction to `b`.
The direct control fits the same estimator to raw `H2₂`. Both see the same
five ordered features `[H1₀,H1₁,H1₂,H2₀,H2₁]`, standardized on training
owners only, with the same supplied positive penalty and unpenalized
intercept. Because the anchor is affine in those features, this is a
comparison of two shrinkage targets, **not a larger linear hypothesis
class**. A poor anchor can lose to direct Ridge. Freeze alpha, calibration,
pair selection, owner identities, sign convention and time reference
independently of held outcomes. Neither CLI performs tuning or model selection.

Each file declares the same measurement spec (protocol, fixture, plane,
device/lot grouping, units, delays and corrections). In each visible row,
`registered_tick` precedes H1; H1 has finished before H2 starts. Each
acquisition must hit its own trigger plus its registered delay, and its
receipt must precede `issue_tick`; issue precedes the actual future H2 delay.
The training-only H2 outcome must be acquired at that future delay and
received no earlier. Use a common tick clock per pair. Missing/late reads,
unsupported pairing or fixture mismatch attested by a false qualification
flag yield a row marked `hold` with null predictions, not a substituted
value. Mismatched packet spec, nonmembers, duplicate owners, unknown JSON
fields (including held labels), and malformed numbers are errors.

Each physical owner contributes **one preselected pair** to keep equal
weight; do not invent owner names to fit repeats. Distinct fit and held
owner rosters are compulsory. Query any subset of the preregistered held
owners at most once per file. The result records the registered, submitted,
and issued counts; unsubmitted owners are not successes. Across files and
across aliases, real physical identity, actual qualifications, historical
label exposure and valid splits remain the caller's responsibility. A
fit accepts 2–4096 owners plus 1–4096 held owners. Model artifacts contain
the spec, held roster, training count, alpha and two numerical summaries.
Feature origins are training-column means, not the first owner's feature tuple:
no training rows, training owner IDs, or labels; the artifact is **not**
privacy protection. Prediction only restores the two numerical models.

In the signed synthetic files H1 at the target is −7, the corrected early
differences are +1 and −3, and `w=3`; the affine point is −17. Training
targets have correction −6.5, so the hybrid predicts −23.5. The supplied
numbers are deliberately large synthetic arithmetic fixtures, not actual
test currents or suggested settings. If future data violate the qualified
relationship, the anchor, learned correction or both may fail. Evaluate all
arms on the same submitted roster and report holds separately.

For a data-selected compromise between these two fixed Ridge arms, see the
[strict whole-owner OOF blend](iv_paired_reference_oof_blend.md).
