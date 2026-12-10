# Predict every registered signed I–V knot for a held device

This native, outcome-free prediction command emits the whole *discrete* outward/return curve, not one selected voltage. In the synthetic fixture the forward and return branches both contain exactly +1 V. Their predictions for held-X are **+6 µA and +3 µA**, respectively. Keeping branch identity makes that difference possible; a voltage-only lookup would silently collapse it.

From the repository root (use fresh output paths):

```sh
cargo run --manifest-path rust/Cargo.toml --locked -p clotho-cli -- fit-iv-complete-grid-ridge --input examples/iv_complete_grid_ridge/train.json --out grid-model.json
cargo run --manifest-path rust/Cargo.toml --locked -p clotho-cli -- predict-iv-complete-grid-ridge --artifact grid-model.json --input examples/iv_complete_grid_ridge/query.json --out grid-output.json
```

The prediction process needs only the fitted model and the label-free query. It does not read a training file or fit again. New files are published without replacing an existing output.

## Target, split and estimator

1. Register an **ordered** feature list, fixture, protocol and signed voltage grid. A knot key is `(branch, bias_uv)`, with integer microvolts. Each named branch is contiguous, has at least two distinct knots and moves strictly up or strictly down. The grid contains both positive and negative voltages and at least one sweep in each direction. It need not include or close at zero.
2. Register disjoint, canonical **physical device owner** IDs. Keep all repeats of a device together; never use a row split of its sweeps. Each owner supplies one feature vector available strictly before prediction, which itself is strictly before its first sweep. Registration must precede issue; the time fields use one clock per owner. Features must be obtainable without observing the target cycle. Repeats are paired with their signed current at exactly each listed acquired branch/voltage in acquisition order. No filling of non-observed zero, interpolation, missing-repeat deletion, endpoint synthesis, order-repair or voltage rounding is performed. A shortened/unsigned run is not evidence for an unobserved branch.
3. For each owner, independently take the **arithmetic mean of its complete repeats** at each knot. Every owner contributes **one** feature/mean-curve pair regardless of repeat count. This predicts a per-device mean response under that registered protocol, not a draw from the distribution of cycles. All point heads use exactly the same training owners, features and positive alpha.
4. Per knot, minimize `sum_i (y_ik - b_k - z_i·w_k)^2 + alpha*||w_k||²`, where features are standardized using training population deviations, the intercept is unpenalized, and the scale/constant-column conventions match native Ridge. Stacking these scalar solutions gives ordinary multivariate-response Ridge, **not** a learned physical coupling, covariance or uncertainty band. The numerical solver currently performs one fit per head; the wire artifact stores only one feature transform and the per-knot coefficient, intercept and inverse target scale. For a fair same-information comparator, use the identical physical split, complete repeats, owner weights, features, grid and alpha for independent scalar Ridge; point predictions should agree to numerical precision.

## Reading the fixture

The fixture has three synthetic training owners, with 1, 3 and 2 signed repeats respectively. Their scalar process indices are −1, 0 and 1 (second feature constant). With alpha = 3 for three equally weighted owners, the single varying feature's slope shrinks by `3/(3+3)=1/2`. At query index 2, the eight predicted currents in grid order are approximately **[4, −6, −2, 6, 3, 3, −7, 3] µA**. JSON outputs stay in amperes. Index 2 is deliberately outside the toy training span to make the analytic check easy; it is not evidence of external validity. The other two enrolled owners are not silently dropped: one is missing a feature; one reports its features exactly at, not strictly before, issue.

| Input | Enforced behavior |
| --- | --- |
| Missing, extra, wrong-order, wrong-bias, missing-current or substituted training point | Reject the fit; no artifact. A genuine observed zero current is valid. |
| Held owner in training, duplicated ID or duplicated repeat start | Reject. Distinct strings claimed to be the same physical device cannot be resolved by software; group aliases upstream. |
| Query with labels, extra fields, wrong feature width, wrong grid/order/fixture, unknown or duplicate owner | Reject the packet; no output. |
| Valid enrolled owner with a null feature, late feature, unregistered issue order or unrepresentable prediction | Return `hold`, explicit reason and `curve_a:null`. Missing features never become zero. |
| Nonempty query with only some of the held roster | Emit absent owners as `hold/not_submitted` as well. Rows are in canonical owner-ID order. `registered_held_owners`, `submitted_owners` and `issued` are separate denominators. |

Training requires 2–256 owners, 1–32 repeats per owner, 1–16 features and 4–128 ordered knots. The registered holdout roster has 1–256 owners. JSON inputs are bounded at 16 MiB, and the model at 256 KiB; not every combination of maxima fits the byte cap. Bounds are resource limits, not data sufficiency requirements. The model size grows with feature/target width and held-roster length, **not** number of training owners or repeats. It contains held identifiers and learned summaries; row-free is not anonymization.

The contract checks declared IDs, ticks, units and keys. It cannot discover undeclared owner aliases, post-outcome feature leakage, preprocessed/rounded measurements, omitted bad repeats, or false metadata. Integer microvolts must agree exactly; do not quantize raw floating acquisition records to force a pass. Predicting all registered knots is not predicting between knots. This fixture proves neither a silicon accuracy improvement, physical mechanism, uncertainty calibration, generalization to new lots/processes nor an advantage over scalar Ridge or TabPFN. Prospective evaluation requires frozen knots, train-only tuning (if any), blinded physical/device or lot splits as claimed, per-owner/full-curve errors and hold counts.
