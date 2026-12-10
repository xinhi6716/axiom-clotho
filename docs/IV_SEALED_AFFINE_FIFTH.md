# The fifth reported point, issued before its acquisition

Can an affine trace plus one unknown decaying pole survive a genuinely later read? Use this exact, deliberately narrow baseline: five equally spaced, instantaneous points on one uninterrupted, qualified device/fixture trajectory. Only the first three readings are exact; the fourth and fifth have separate, prebound, signed additive errors. The rate band is registered independently. Readings may be in A or V. This is **not** the bounded-curvature, integrated-aperture or two-pole model.

## What is forecast

For the noiseless points, write `x[j] = B+C*j+A*r^j`, with any signed amplitude and `0 < r_low <= r <= r_high < 1`. Let `a = y2-2*y1+y0`, `d = 2*y2-y1`. If the fourth instrument report is `w3=x3+e3`, its feasible true values are the intersection of two closed intervals:

1. `[w3-e3_high, w3-e3_low]` from the calibrated readout;
2. the sorted endpoints `d+a*r_low, d+a*r_high` from the fixture family.

An empty intersection rules out this model *in the prefix*; it cannot be credited as an accurate fifth-point prediction. When `a!=0`, each feasible `x3` fixes `r=(x3-d)/a` and `x4=2*x3-y2+(x3-d)^2/a`. This map is increasing on the feasible section: its derivative is `2+2r>0`, even when the amplitude is negative. Both section endpoints are attainable. In fact `A=a/(1-r)^2`, and the first two observations uniquely set the affine coefficients. Add the independent signed fifth-error endpoints to obtain the sharp **reported** band, not a confidence interval. If `a=0`, the pole amplitude must vanish: require `x3=d`, retain the entire registered rate range as unidentified, and use `x4=2*d-y2`. Output numbers use `[negative, [binary-encoded continued-fraction terms]]`; input numbers use `[i64 numerator, positive i64 denominator]`.

In [the synthetic query](../examples/sealed-affine-fifth/query.json), the fourth reading is 1/8 with error ±1/16. A plug-in extrapolation gives only 1/16. The honest fifth band is **[−7/64, 17/64]**. A different control, two fixture poles with equal amplitudes and rates 1/4 and 3/4, produces `(2,1,5/8,7/16,41/128)`. Its first four exact points imitate one pole with `r=3/10`; the issued fifth is 49/160, missing by 9/640. This is a fixture-only miss, not evidence of device memory.

## How to issue and score

```sh
clotho predict-iv-sealed-affine-fifth --input examples/sealed-affine-fifth/query.json --out issue.json
clotho score-iv-sealed-affine-fifth --prediction issue.json --seal seal.json --input observed.json --out score.json
```

Use **fresh output paths**. The issue query accepts four past readings only; its target contains an ID and intended **future** grid tick, no fifth reading. The scorer recomputes the canonical issue from its own query, compares bytes and requires a separate external seal. Synthetic companions for the included example (substitute the lowercase SHA-256 of the exact bytes in `issue.json`):

```json
{"schema":"clotho.iv-sealed-affine-fifth-seal.v1","slot_id":"trial-001","receipt_clock":"ledger","prediction_sha256":"<sha256 of issue.json>","issue_window":[45,46],"unique_external_slot_qualified":true}
```
```json
{"schema":"clotho.iv-sealed-affine-fifth-observed.v1","slot_id":"trial-001","identity":{"device":"synthetic","route":"R","plane":"terminal","preparation":"A","point_operator":"instantaneous","grid_clock":"grid","receipt_clock":"ledger","unit":"V"},"target":{"id":"p4","grid_tick":4},"acquisition":[50,51],"available":[52,53],"qualified":true,"reported_band":[[1,16],[1,16]]}
```

The point grid determines spacing in the physical model. The **separate common receipt clock** bounds each acquisition, when its result became available, and the externally sealed issue. Absolute offsets between the two clocks need not be compared. On the receipt clock:

- Independent registration of the hard bounds must finish **before** the first acquisition. The four acquisitions must be ordered and each must finish before its result is available. Prefix results can arrive out of order.
- All four results must already be available **before** sealing, and the seal must finish **before the target is acquired**, not merely before the result arrives. The target must actually be the specified point on the registered grid. The acquired result must subsequently be available.
- Every “before” compares the earlier window's **upper** end strictly with the later window's **lower** end. Touching bounds, overlaps, absent clocks, wrong IDs, altered operators, unqualified priors or missing labels cannot be scored. Bad schema, reversed active intervals or digest/canonical-byte mismatches are errors rather than negative model outcomes.

For one registered opportunity, a qualified closed observed band is `contained`, `partial_overlap`, or `outside`. The observation band bounds the **reported** value (a singleton for an exact recorder); it is not another copy of the same analog error. Each valid scored/abstained invocation exposes `registered=1`, `scored`, and `unscored`. Keep *every* predeclared external slot in the trial ledger; a missing invocation is not counted automatically. Do not reissue alternatives or rerun until an interval passes.

A caller must independently establish that calibration/identity flags are warranted, that the seal is the **sole immutable pre-acquisition entry for this target**, and that the held record is the unique matched acquisition, not a selected repeat. A hash binds bytes. It cannot timestamp or authenticate an external log, reconstruct an acquisition, verify that a meter used a point operator, or establish hardware and device causality. A hand-authored seal demonstrates serialization only.
