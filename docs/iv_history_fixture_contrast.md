# Does the change itself depend on the prepared history?

`bound-iv-history-fixture-contrast --input QUERY.json --out NEW.json` is an **after-acquisition** calculation. At two attained delays from a qualified trigger, compare the late-minus-early change under history H2 with the same change under H1. This is not two absolute levels, a future-point predictor, or a fit to an assumed settling curve.

## What cancels, and what does not

Write the measured terminal signal as `Y[h,t] = X[h,t] + F[h,t]`. Here `X` is the signal after the *declared additive fixture term only*; it is not necessarily the intrinsic device signal. With the histories in input order define

    C(Y) = (Y[2,L] - Y[2,E]) - (Y[1,L] - Y[1,E])
    C(X) = C(Y) - C(F).

A perfectly shared waveform of **any shape** contributes exactly zero to C(F). So do history-specific constant offsets. Neither matched nominal settings nor a common fixture identifier proves that C(F)=0. For unequal loads, different gain, perturbed state, read-induced changes, time-register error, or a changed path, exact cancellation can be false. Supply an independently established **signed closed hard bound on C(F)** valid for this exact protocol, or HOLD. An error limit on a single read, or on one instantaneous H2−H1 difference, is not a bound on C(F). If only independent late/early mismatch bounds `M_L, M_E` are defensible, subtract the full intervals `M_L−M_E`, not their centers. A shared fit or uncertainty estimate learned from these four outcomes is not an independent certificate.

Each of the four read intervals must jointly contain its attained terminal quantity. For interval subtraction use `[a,b]−[c,d]=[a−d,b−c]`. The signed coefficients on H1E, H1L, H2E, H2L are `+1,−1,−1,+1`. The result is conservative without independence; using the Cartesian product may be loose when other correlations are known. Ranges, margins and signs use exact arithmetic on finite input binary64s. A positive lower bound (or negative upper bound) excludes *zero for this adjusted contrast*. Equality with zero is not exclusion. It does not select a pole count, prove intrinsic memory or hysteresis, identify a mechanism, establish causation, or predict another run.

## Eligibility and same-observation control

Use [the synthetic runnable query](../examples/history-fixture-contrast/query.json) as the complete wire example. Times are seconds in one externally qualified clock, terminal units are A or V. The two histories must have distinct known IDs and the same known device, measurement plane, route, reference, and probe protocol. The separate qualifications attest:

- Both trigger origins have the same physical meaning; attained acquisition and receipt times are known. Within each run: trigger ≤ early < late, acquisition ≤ receipt, and each receipt **strictly precedes** cutoff. The two occupied windows [trigger, late acquisition] on this **single device** must be strictly disjoint on the common clock; relabeling the same trace or touching at an unresolved turnover time is not a second prepared history. Either run may occur first. Synchronous acquisition/receipt is allowed. The two actual delays relative to each run's own trigger must agree across histories at each point, exactly in binary64-input rational arithmetic. No approximate matching, snapping, interpolation or target/requested times.
- Both reads probe the same physical observable, applied terminal condition, sense sign and point operator, not mismatched finite apertures. Starting preparation, resets, environmental conditions and probe-induced disturbance are qualified alike except for the explicitly assigned history. The common additive reference model and four simultaneous hard bands are independently justified for the matched runs. A reused name is not this attestation. An uncontrolled/missing factor, unavailable point, or clock without that interpretation must be marked unknown.
- `fixture.independent_qualified` certifies the differential fixture-change interval for these **ordered histories, device, delays, excitation, preparation, plane, path, reference and units**. Its receipt must strictly precede *both* triggers. Missing calibration never defaults to zero. A swap of histories requires swapping their metadata and negating the linked bound.
- Optional `unlinked_control.history_changes = [D1,D2]` gives separately qualified per-history *fixture* late-minus-early change **marginals**, in the same units, for the identical observations. When prefrozen and independently qualified the comparison drops only the cross-history linkage: `U=D2−D1`, control `C(Y)−U`. The joint model uses `C(Y)−(U ∩ C(F)_certified)`; disjoint certificates yield HOLD, not an empty physics result. A strict reduction is logical tightening, **not** a measured accuracy gain. The optional control is null if absent, not qualified, missing, or too late. Do not substitute per-history *signal* changes for fixture marginals.

Run from the repository root with the built native binary:

    rust/target/debug/clotho bound-iv-history-fixture-contrast \
      --input examples/history-fixture-contrast/query.json --out new-result.json

In this **synthetic units-A illustration**, terminal readings are 0→0 and 0→1. With C(F)=[0,0], the adjusted result is [1,1] A; with unlinked fixture marginal changes both [−1,1] A the same measurements allow [−1,3] A instead. Setting C(F)=[1,1] makes the adjusted contrast [0,0]: the raw difference is compatible with fixture mismatch alone. No actual device or metrology observations were used.

All `*_cf` bands contain two endpoint encodings `[negative, [binary continued-fraction terms]]`. HOLD provides no numeric contrast, no sign, and no query echo. A reversed or nonnumeric *eligible* hard band is an input error and creates no new file. Calibration and readout validity must come from independent evidence; this command cannot verify a lab attestation.
