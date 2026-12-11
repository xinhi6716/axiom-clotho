# Whole-device prediction with a frozen branch basis

Two predictions, one fit. The direct control fits a native Ridge head at every **signed, ordered** grid knot from the same pre-sweep process vector. The structured arm shrinks within-block departures from a preregistered constant or affine current-versus-voltage relation. Its only extra information is the declared block partition and shrinkage, never a held current, threshold location, or completed sweep. This is a *shape prior*, not a device mechanism or a guaranteed accuracy improvement.

From the repository root (outputs must not already exist):

```sh
cargo build --locked --manifest-path rust/Cargo.toml -p clotho-cli
BIN=rust/target/debug/clotho
DEMO=examples/iv_branch_basis_ridge
"$BIN" fit-iv-branch-basis-ridge --input "$DEMO/train.json" --out /tmp/basis-model.json
"$BIN" predict-iv-branch-basis-ridge --artifact /tmp/basis-model.json --input "$DEMO/query.json" --out /tmp/basis-pred.json
```

## How to freeze the basis

In training, supply `{schema:"clotho.iv-branch-basis-ridge-fit.v1",basis,training}`, with the unchanged [complete-grid training packet](../iv_complete_grid_ridge/README.md) inside `training`. A query has `{schema:"clotho.iv-branch-basis-ridge-query.v1",basis,query}`; the nested query is the unchanged, target-free complete-grid query. The query and artifact must agree exactly on basis, ordered features, voltage keys, protocol and fixture. Declare these before examining held responses. File equality checks cannot establish when a human selected a prior.

```json
{"blocks":[{"end":3,"degree":1,"shrink_ppm":1000000},
           {"end":6,"degree":1,"shrink_ppm":1000000}]}
```

Ends are exclusive. Starts are 0 or the preceding end. Every nonempty block must contain exactly one named branch and polarity; 0 V is separate. Degree 0 fits a constant, degree 1 a line in the **actual registered integer-microvolt coordinates** (at least two distinct knots). Multiple blocks can divide a branch if their boundaries were fixed in advance. All knots are weighted equally, not by voltage spacing. No missing voltage is interpolated, no current is zero-filled, and matching voltages on different sweeps stay distinct. Voltage polarity is fixed; the current sign and slope are not forced.

For the direct predicted block vector `d` and the registered design `B=[1]` or `[1,V]`, project unweighted by least squares onto its column space: `p=P_B d`. The structured prediction is `(1-lambda)d + lambda*p`, `lambda=shrink_ppm/1,000,000`. Zero shrink reproduces the direct predictor exactly; full shrink removes all components orthogonal to the registered basis. This is a linear output regularizer on a shared process-to-current map, not a second model with more information. Complete measured training repeats are averaged within each owner before Ridge; one owner, one fitting row. The row-free artifact has one shared feature-scaler set, fitted per-knot heads, and frozen plan. No sweep is reopened on replay.

## Same prediction, opposite scientific verdicts (synthetic)

In this fixture the only submitted eligible owner has positive knots at 0.1, 0.2 and 0.4 V. Its direct predictions there are **[102,97,101] µA**; the affine projection gives **[100,100,100] µA**. The negative-going predictions are **[−10,−20,−40] µA** in both arms. The residual [2,−3,1] has zero mean and zero voltage moment; only **14/30,014 = 0.0466%** of the three positive current samples' squared norm lies off the affine basis.

* If the held curve is flat at +100 µA, the projected arm's six-knot RMSE is 0 and direct's is **1.528 µA**.
* If the local dip is real and the held positive curve is [102,97,101] µA, the RMSE ranking reverses. An operating rule “did current drop by ≥4 µA between the first two positive knots?” answers **yes** for direct (5 µA), **no** for projected (0 µA). It is a thresholded adjacent-knot diagnostic, not physical SET/RESET identification.

Both worlds share the same training/query files and all features; the alternative outcomes above are illustrations **outside** the query, not evidence of which model wins on a device. Evaluate curves, local switching behavior and abstentions on identical held physical owners / whole process groups, rather than tuning breakpoints to held traces.

The sorted held roster stays in the output, including `not_submitted` and missing-feature holds. `issued` counts **paired** predictions. Each row exposes `direct_curve_a` and `basis_curve_a` in amperes. If projection overflows, underflows to zero, or its normalization loses a nonzero current to subnormal precision, the row holds with `basis_numeric_range`, retains its valid direct curve, and does not increment `issued`; it remains in the registered denominator. The artifact is for point prediction only; it does not estimate uncertainty, continuous voltages or transport parameters.
