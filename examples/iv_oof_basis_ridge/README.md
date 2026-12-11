# How much branch smoothing survives a whole-owner test?

This native fit learns **one** shrinkage strength for the complete signed I–V
curve. It never selects a new strength per owner, knot, branch or held label.
Its two controls are exactly the same row-free per-knot Ridge model with zero
shrinkage and with full projection onto the preregistered branch basis.

```sh
cargo build --manifest-path rust/Cargo.toml --locked -p clotho-cli
BIN=rust/target/debug/clotho
D=examples/iv_oof_basis_ridge
OUT=$(mktemp -d)
"$BIN" fit-iv-oof-basis-ridge --input "$D/train.json" --out "$OUT/model.json"
"$BIN" predict-iv-oof-basis-ridge --artifact "$OUT/model.json" --input "$D/query.json" --out "$OUT/answer.json"
```

**Synthetic counterexample.** Four design owners share a reproducible
positive-branch drop. Each has a larger negative-branch fluctuation whose
sign alternates across owners. All process inputs and all four owners are
unchanged between comparisons. If whole-curve squared error alone is the
criterion, full smoothing wins, but it erases the drop for **4/4** validation
owners. Protecting true drops already detected by the direct model selects
**25% smoothing**; the remaining drop is exactly at the registered threshold
and passes. It improves inner validation SSE versus direct without sacrificing
any of those four hits.

| Shrinkage | OOF sum of squared errors (µA²) | Lost direct hits / 4 |
|---:|---:|---:|
| 0% | 5,174.01 | 0 |
| 25% | 4,549.29 | 0 |
| 50% | 3,968.63 | 4 |
| 75% | 3,432.03 | 4 |
| 100% | 2,939.49 | 4 |

The event is **signed current at knot 0 minus knot 1 ≥ 3 × 2⁻²⁰ A**
(2.86102294921875 µA), not a physical SET/RESET label or an inferred
threshold voltage. The fitted held query predicts a drop of 3.814697265625 µA
with direct, 2.86102294921875 µA with selected shrinkage, and zero with full
projection. No held current is given to the predictor. The table uses
*design-owner* validation, not independent outer-test performance.

## Protocol and replay

1. Register an ordered voltage grid, branch/polarity-local blocks
   (exclusive end, degree 0 or 1), one positive adjacent-knot operating-drop
   threshold, and a strictly increasing menu of 2–9 integer ppm values
   including 0 and 1,000,000. Freeze these and the Ridge penalty before
   looking at the final test owners. Degree 1 uses actual integer microvolts,
   not array indices. Input packets use the [same signed-grid schema and
   registration rules as the direct predictor](../iv_complete_grid_ridge/README.md).
2. Every design owner supplies one process vector and one or more complete
   repeats; repeats are averaged within owner. Leave the owner's **entire**
   row out and refit all scalers, target transforms and Ridge coefficients.
   Project the omitted owner's direct prediction using every candidate.
   Any invalid prediction aborts the fit rather than changing the denominator.
   Limits: 3–48 design owners, 1–8 features and 4–64 knots.
3. Pick the lowest sum of squared errors over all owners and all knots,
   weighted equally; compare the exact dyadic values of the binary64
   predictions and observed owner means. When `protect_direct_hits` is true,
   exclude a candidate for losing **any** true validation drop the direct
   model caught. It may still have false alarms or miss drops direct also
   missed. With no observed direct hits the guard is vacuous; see
   `positive_owners`, `misses`, `false_alarms` and `new_misses`.
   On an exact score tie, pick the smallest shrinkage. `sse_cf` encodes
   A² as [sign, unsigned binary continued-fraction coefficients].
4. Refit direct Ridge once on all design owners. The artifact contains the
   final model, frozen selection and aggregate validation scores, not design
   identities, raw observations, or fold predictions. Query only the
   preregistered held roster, with the *same* selection contract and process
   vector available before its sweep. Rows distinguish direct, selected
   and full projections and their threshold decisions; missing/late rows
   remain in the denominator. If the full comparator is numerically
   unrepresentable but selected is valid, its reason is reported separately.
   `issued` counts valid **selected** predictions.

The guard operates on inner design folds only; it cannot promise a test hit,
a false-alarm rate, cross-lot generalization or device-mechanism discovery.
Changing process or acquisition route calls for an outer holdout with those
entire groups reserved. The caller must identify physical owners correctly.
