# How much of a matched-history reference should Ridge keep?

The forecast target is the later H2 signed terminal **report**, not an unobserved
state. Every arm gets exactly the five attained, available H1/H2 reports and the
same preregistered fixture, current plane, delays and positive Ridge alpha. The
two fixed comparators are ordinary direct Ridge `D` and the calibrated affine
reference plus a Ridge residual correction `H`; see the
[fixed-arm contract](iv_paired_reference_ridge.md). No new sensor or read is used.

The group unit is a physical device **or** a physical lot. Preselect just one
complete pair per owner; do not rebrand repeats as distinct owners. For each
of 3–12 design owners, remove that owner's whole pair, fit **both** regressions
from scratch (including centering and scale), and predict its later report
using only its five visible reads. Its later report first participates when
scoring these two out-of-fold (OOF) forecasts. For folds indexed by owner,
the fitted direct-arm weight solves

```text
minimize over 0 <= w <= 1: max_i |w D[-i](x_i) + (1-w) H[-i](x_i) - y_i|.
```

With one pair per owner this is worst-owner MAE. Minimization is exact relative
to the two **binary64** arm forecasts and observed binary64 outcomes, not an
exact Ridge solve. It enumerates piecewise-linear loss intersections over the
whole continuous interval (no grid). If weights tie, use the midpoint of the
entire optimal interval. Only then refit both Ridge arms on all design owners.
The artifact retains their two numerical summaries, spec, alpha, training owner
count, predeclared held roster, direct weight and aggregate OOF diagnostics.
No training identities, reads, target rows or individual fold forecasts are
exported. This is not differential privacy.

## Try it

From the repository root with a built `clotho` executable on PATH:

```sh
sed 's/clotho.iv-paired-reference-ridge-fit.v1/clotho.iv-paired-reference-oof-blend-fit.v1/' \
    examples/paired-reference-ridge/synthetic-train.json > train.json
sed 's/clotho.iv-paired-reference-ridge-query.v1/clotho.iv-paired-reference-oof-blend-query.v1/' \
    examples/paired-reference-ridge/synthetic-query.json > query.json
clotho fit-iv-paired-reference-oof-blend --input train.json --out model.json
clotho predict-iv-paired-reference-oof-blend --artifact model.json --input query.json --out predictions.json
```

These deliberately large synthetic currents are arithmetic examples, not operating
settings. Their H2 outcome is the calibrated affine reference minus 6.5, so the
OOF selector puts **zero** weight on direct Ridge. On the held vector, the affine
point is −17 and the forecast −23.5. For a matched-information wrong-prior
control, set every training target to −6.5: the selected direct weight becomes
**one**, and the held forecast is −6.5. A third fixture sets training truth to
`−6.5 + 0.25 × calibrated_reference`: the selected direct weight is about
0.75; the held forecast is −10.75 within binary64 rounding. The fixed arms
miss this interior truth individually. Test all three with
`cargo test --manifest-path rust/Cargo.toml --locked -p clotho-cli --test iv_paired_reference_oof_blend_workflow`.

## Read the result

* `direct_weight_cf` multiplies **direct Ridge**; `1−w` multiplies the hybrid.
  The model's OOF diagnostics give the entire minimizing interval, the minimized
  worst-owner absolute error, and the two fixed worst-owner errors **in direct,
  hybrid order**. They are design diagnostics, not independent test scores.
* Every eligible query row reports the exact interpolated `oof_blend_cf`, its
  adjacent binary64 outward bounds `oof_blend_binary64_outward` and all four
  fixed-arm outputs. Canonical exact values are `[negative, [base-2 CF terms]]`.
  Equal bounds mean exactly representable; adjacent bounds only describe
  representation of this point, **not predictive uncertainty**.
* Query missing/late/unsupported rows are explicit HOLDs, with no predictions.
  All fitted arms use the same row eligibility. Report registered/submitted/
  issued counts separately. Invalid/duplicate IDs, spec mismatch, held-label
  injection, malformed models or unknown fields fail the packet. One-file input
  limit 1 MiB; 1–192 predeclared held owners and at most one row per submitted
  held owner. Existing destinations are never overwritten. The user must resolve
  physical aliases and declare the fixture independently; the parser cannot.
* Never use outer-held labels to choose alpha, input convention, weight, eligible
  owners or which arm to publish. Lower worst-owner OOF loss is assured by
  optimization, **not** lower error on a new lot. If the synthetic held truth
  changes from `−6.5+0.25×reference` to `−6.5+reference`, the same unlabeled
  query still returns −10.75, now 12.75 from the changed truth. There are no
  new measured-device results or silicon validation here.
