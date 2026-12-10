# Forecast the second history's target using an attained first history

`clotho predict-iv-paired-history-target --input examples/paired-history-target/synthetic-query.json --out prediction.json`

This command predicts **one future terminal report** on the second of two sequential histories of the same device. The first history's report at the target delay is already known. The second contributes only its 2–5 earlier, attained prefix samples; a target-bearing second-history array is refused. The target is a registered sample, not an inferred waveform between samples.

**Evidence contract.** Before the first trigger, independently register both histories, the ordered delays, reference plane and read protocol, maximum allowed trigger separation, joint signed-error contract (including the future report's error box), and the affine-difference null. Use the same trigger-relative acquisition aperture, drive, additive fixture waveform and relevant initial conditions across preparations. Five explicit attestations bind those assumptions; they are not authenticated hardware evidence. Distinct named histories, identical known device/path/plane/reference/protocol, and nonoverlapping acquisition spans are required. All first-history samples including the target must be received before the second trigger. Every second-history prefix sample must be received strictly before issue; issue must precede the registered second-history target. Acquisition and receipt can coincide. Trigger separation may equal, but not exceed, its independently registered maximum. Missing, late, stale or unmatched data yields HOLD with no numerical forecast. Signal and error units must both be the declared A or V. Unsupported or malformed active fractions are refused.

**Model.** At matched delay t write the reports as Yh(t)=Xh(t)+F(t)+eh(t), with arbitrary but common F and additive signed report errors eh in closed hard intervals. Hypothesis: X2(t)−X1(t)=a+bt at the registered prefix and target delays. Compute each corrected prefix difference interval [Li,Ui] from (Y2−e2)−(Y1−e1). Fix future differential z=a+bT, T later than all prefix delays. Each prefix restricts b to [(z−Ui)/(T−ti), (z−Li)/(T−ti)]. These closed one-dimensional intervals intersect precisely when every pair intersects. Equivalently for every i<j set λ=(T−ti)/(tj−ti)>1 and enforce

    (1−λ) Ui + λ Lj ≤ z ≤ (1−λ) Li + λ Uj.

Intersect these intervals; an empty intersection means no affine differential explains the attained prefix, not missing evidence. Add the *known* first-history target report minus its signed error, and the future second-history signed error, to obtain the forecast for Y2(T). The same two operations on just the latest prefix pair provide a comparator with less information. Intersecting **all** pair projections is already the full joint solution, not an inferior comparator. Each endpoint provides one common line, admissible corrected readings and signed errors for every prefix point, and the endpoint target error decomposition.

**Synthetic example.** At delays 0,1,2 the corrected differences are {0},[0,2],{2}; at T=4 they force z=4. The first-history target reads 31 A with error [−1/4,1/2] A. The future second-history error is [−1/2,1/4] A. Its predicted report is [34,71/2] A versus [32,75/2] A from the latest pair alone. The fixture itself may be highly nonlinear. Independent per-row choices inside the declared simultaneous boxes make the endpoints sharp; known cross-row dependence may shrink the true range. Unmatched fixtures, device history outside the affine family, or unqualified targets invalidate this interpretation. A fit is not evidence of device memory; failure is not a physical mechanism diagnosis. No hardware is operated.

For exactly three matched prefix delays, the
[bounded discrete-curvature forecast](IV_CURVATURE_HISTORY_TARGET.md) relaxes
the affine differential and separates a registered target-only fixture offset
from the predicted terminal difference.
