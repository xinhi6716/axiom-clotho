# Can a reference monitor predict the fixture contribution at the fifth read?

Five equally spaced DUT readings do **not** tell us which part came from a device. Consider the same trace in two synthetic worlds:

| World | Fixture | Latent DUT contribution | Measured sum |
|---|---|---|---|
| Two fixture modes | `A r^k + B s^k` | 0 | `A r^k + B s^k` |
| One fixture mode plus a device component | `A r^k` | `B s^k` | `A r^k + B s^k` |

The sums agree for every k, not just five points. With `r=1/4, s=3/4`, both the same-sign pair `A=B=1` and the opposed pair `A=2, B=-8` demonstrate the ambiguity. Rejection of a single exponential in the aggregate cannot select a world. Assigning a component to the simulated DUT is not an experimental demonstration of memory.

Here the extra information is **two independent acquisitions of a reference-only signal**, each with a separately calibrated transfer into the DUT measurement plane. The input contains **no DUT readings**. The target is the additive fixture contribution at the registered *future* grid position k=4, not the total fifth reading, an internal device voltage, or an estimated pole count.

## Run the counterfactual

From the repository root, with a Rust toolchain:

```sh
cargo build --manifest-path rust/Cargo.toml -p clotho-cli --bin clotho --locked
rust/target/debug/clotho predict-iv-two-mode-reference \
  --input examples/two-mode-reference/independent-monitors.json --out new.json
cargo test --manifest-path rust/Cargo.toml --locked -p clotho-cli \
  --test iv_reference_mode_observability_replay -- --nocapture
```

In the example both loadings equal one, so the reference bands are exactly `[2,2]` at k=0 and `[5/8,5/8]` at k=2. The forecast is **[41/128,41/128] V**: both modes can be entirely in the fixture. Change the two reference levels to `1` and `1/16` (the second world); the forecast is **[1/256,1/256] V**. Subtracting these from the same later terminal reading would leave 0 or 81/256 V respectively. Subtraction is a separate, post-target comparison and does not by itself identify a mechanism. With opposed amplitudes the same construction leaves 0 or −81/32 V. These are invented signals, not a fit to a published trace.

## Model and exact certificate

Let `x=(A,B)` be the same unconstrained signed modal amplitudes for both references and the target. The calibrated ratios `0<r,s<1` must be distinct and specific to the physical tick spacing. A monitor with known signed sensitivity `(a,b)` at tick k sees only the row `m=(a r^k,b s^k)` applied to x; its closed band bounds the true value after independent offset/drift correction. Target row `t=(c r^4,d s^4)` uses the calibrated *target* loadings. The target is not a future monitor report. The executable projects the two complete band constraints onto `t·x`:

* Rank two: solve `t=w0 m0+w1 m1` using two determinants. Multiply each original band by its signed weight, then add (swap endpoints for negative weights). Every endpoint can be realized since the map from x to both report means is invertible.
* Rank one: choose one nonzero reference row and intersect the scalar intervals imposed by **both** monitors. Inconsistent proportional/zero monitors return `incompatible_reference_bands`. If t is proportional to the row, this interval still gives a bounded target although both amplitudes are not identified. Otherwise the returned direction changes the target while leaving both monitors fixed; multiples produce arbitrarily separated fifth values.
* Rank zero: empty if either band excludes zero, [0,0] for zero target, unbounded otherwise. Empty feasible set is not unbounded support and is not evidence of a device effect.

Bounds are sharp for all amplitude pairs consistent with the stated Cartesian hard bands, not for unknown coupled uncertainty. The output uses the repository's signed continued-fraction encoding `[is_negative, ["binary quotient", ...]]`. Numeric input uses exact signed i64 numerator/positive i64 denominator pairs. A bounded interval is closed. The output refuses to overwrite an existing file.

## Which two past times? Compare the full equal-budget menu

For the example rates and all loadings equal to one, take exactly two reference acquisitions with the same symmetric hard error ±ε and fixed availability. The *worst fifth half-width*, before seeing any data, is `ε (|w0|+|w1|)`. It is independent of the two actual levels. All distinct tick pairs, same model and budget:

| Ticks | Worst half-width / ε |
|---|---:|
| 0,1 | 199/256 |
| **0,2** | **169/256** |
| 0,3 | 199/256 |
| 1,2 | 1 |
| 1,3 | 217/256 |
| 2,3 | 19/16 |

Here the two most recent reads are not optimal. A repeated same-tick, same-loading monitor, even with a genuine second acquisition, is unbounded for this target. Time diversity is not universally necessary: two linearly independent calibrated loadings at the same earlier tick are also informative. No ordering above transfers to a different rate, load, noise budget, or availability rule.

## Qualification and a falsification check

* Supply two distinct physical read IDs, the actual earlier reference acquisition/receipt times, and independently known grid origin and spacing. An acquisition must lie exactly on its declared tick (0–3); calibration freeze must strictly precede it, receipt cannot precede acquisition, each receipt must strictly precede issue, and issue must strictly precede the planned fifth tick. The fifth is a **planned point**, not an already observed fifth timestamp. The command checks the supplied chronology, not authenticity, causal delivery, or an actual fifth execution.
* The two known poles, monitor and target sensitivities, offsets and common amplitudes must be independently justified for the actual route, source/return, load, plane and time response. No switching in order to measure a blank is assumed nonperturbing. A preceding measurement from an unrelated dummy run does not supply the same amplitudes. The reference must contain no unknown DUT contribution. No finite-aperture averaging, jitter, third pole, new wafer or load-changing transient is covered. A missing qualification yields HOLD, not a zero-width interval.
* Negative control: a reference blind to the slow mode (`[1,0]` at both reads) sees the same thing in the two worlds. Its correct result is unbounded. Falsely claiming unit sensitivity for **both** modes would assign a spurious 81/256 V residual to a synthetic device with **zero** contribution. A smooth blank curve or a passed rank test does not certify transfer. A useful next test is to repeat a *held, matched* reference target with prespecified calibration and time/transfer checks; failure on a qualified static control rejects the correction, not the device.

There is experimental motivation for testing the measurement plane rather than assuming it. [Shrestha et al., *Analysis and Control of RRAM Overshoot Current*, Sec. III B/Fig. 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC11167943/) varied a probe pad and distinguished the transistor-source monitor from device current. The [hBN study, *Ultra-fast switching memristors based on two-dimensional materials*, Fig. 3/Supplementary Figs. 14–15](https://www.nature.com/articles/s41467-024-46372-y) used discrete-resistor controls and separate DC readout. Neither paper establishes our two-pole law, its transfer coefficients, or the exact bounds for a real instrument.
