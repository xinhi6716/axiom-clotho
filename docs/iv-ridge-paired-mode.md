# Issue a whole signed I–V forecast across a device's registered schedules

Use this when the *same new physical device* will undergo the complete, ordered schedule sequence from a paired calibration. The output describes **all** its registered modes, repeats and voltage knots together. It does not say how changing schedule would change the device.

```sh
clotho predict-iv-ridge-paired-mode-band --artifact model.json --plan plan.json \
  --calibration calibration.json --cal-issued cal-result.json \
  --cal-query calibration-inputs.json --input future-inputs.json --out issued.json
```

The fitted artifact comes from `fit-iv-complete-grid-ridge`. It stores coefficients, scalers, signed grid and protected physical owner IDs, not training rows. Delete the training packet before this command. The protected roster must be exactly the disjoint union of the paired calibration owners and the future owners; the same ID appears in each of its schedule modes. Do not allocate a different physical-owner ID per exposure. The calibrator's public plan and already revealed calibration packet are replayed, not used for retraining.

**Calibration inputs.** `clotho.iv-paired-ridge-cal-query.v1` takes `queries: [{mode, rows}]`. Each row is the native label-free grid query: `owner, registered_tick, features_ready_tick, issue_tick, sweep_start_tick, features`. Every calibrated center is recomputed from the exact fitted artifact and must match the issued historical center at its registered mode and time. The command checks the canonical calibration result bytes. It never reads a future outcome file.

**Future inputs.** `clotho.iv-paired-ridge-query.v1` takes the same `queries` plus `owners, policy_id, registered_tick, issue_tick, mode_schedule_ready_tick, same_paired_design_qualified`. The acquisition order and each mode's expected start are fixed before the first sweep. All future modes for a physical owner use the same issue tick, but their preregistered operating features may differ. The command restores one Ridge model and predicts each whole signed curve. All interval methods share those point forecasts.

**Reading the forecast.** `rows[].modes[]` records center currents in A. Each `joint`, `bonferroni` and `separate` arm records an exact normalized radius and inclusive knot bounds as signed simple continued fractions. A missing finite rank is null. The paired-max arm targets all modes jointly; Bonferroni splits the error allowance across modes. Ordinary separate mode bands retain only their marginal targets. Missing query cells, late or absent features, ties/reversals in planned mode order, or qualification failures do not silently fall back to a different arm. The affected owner stays in the output with no usable joint prediction. The canonical issue must fit the scorer's 1 MiB input limit; choose a small enough batch before the experiment. Schema errors, overlapping owners, or unreproducible calibration are refused without publishing a replacement.

The executable synthetic example `iv_ridge_paired_mode_workflow` fits a nonconstant signed-grid Ridge, deletes its training file, replays calibration and predicts opposite-mode curves for each of three protected future owners. Run `cargo test --locked -p clotho-cli --test iv_ridge_paired_mode_workflow` from `rust/`.
