# Can additive fixture plus a differential drift explain both histories?

`audit-iv-paired-affine-history --input QUERY.json --out NEW.json` checks two **already attained** histories on one device at 3–5 common registered delays. The comparison does not assume a shape for the shared fixture. It asks whether even an unknown offset **and** drift could explain the history difference. It is not a future forecast, a fit to an interpolated curve, or evidence of a specific switching mechanism.

**Observation model.** At registered delay `t_i`, write `Y_hi = X_hi + F_i + e_hi`, using identical sign, unit, measurement plane and probe/readout for both histories. The common additive waveform `F_i` cancels exactly; it can change arbitrarily with delay. A signed hard report error is `e_hi ∈ [l_hi,u_hi]` (reported minus true), not a symmetric error magnitude. For H2 minus H1, the admissible interval is

    [L_i,U_i] = Y_2i − Y_1i + [l_1i − u_2i, u_1i − l_2i].

The tested null is that one `a + b t_i` belongs to **all** these intervals. This permits history-specific differential offset and linear drift; the sign of a single difference or one nonzero slope does not rule it out. The constant-only control fixes `b=0`. If there is known dependence among errors, Cartesian error intervals may be conservative. If the two histories actually see different fixtures, unqualified gain, or unmatched drive, the cancellation itself is invalid.

**Exact sensitivity and witness.** For `s ≥ 0`, enlarge each *difference* interval to `[L_i-s,U_i+s]`. For each `i<j<k`, let `w=(t_j−t_i)/(t_k−t_i)`. A line fits the three expanded intervals iff their two “middle vs outside chord” gaps are at most `2s`:

    L_j − ((1−w)U_i + w U_k)
    ((1−w)L_i + w L_k) − U_j.

Every interval gives a closed convex strip in (offset, slope). By planar Helly's theorem a common line exists iff every triple is feasible. Thus zero or half the largest positive gap, whichever is larger, is the **exact minimum extra differential radius**. This is not per-channel noise, a statistical test or a calibrated confidence level. We also return the adjacent-triples-only minimum for the *same* observations and the constant-only minimum `max(0,(max_i L_i − min_i U_i)/2)`. Equality with a closed band is compatible. A positive result includes a tight triple (zero-based, “above” or “below” the outside chord); a line supplied at the minimum radius establishes the opposite bound. Endpoints need not be on a grid. Its slope is signal units per registered tick, offset the line value at delay zero.

**Eligibility.** See the [complete synthetic input](../examples/paired-affine-history/synthetic-query.json). Every signal/error value is an exact signed fraction `[numerator,positive denominator]` of i64s. Delays and clocks are integer ticks on an independently qualified common time base. The roster, readout, drift null, fixture match, and signed error procedure must be fixed independently **before both triggers**. The error boxes must jointly cover the readings under that procedure, not be tuned afterward. Distinct named preparations on the *same* device, route, plane, reference and protocol must match except for assigned history. The two occupied trigger-through-final-acquisition spans cannot overlap or touch. Each actual acquisition minus its own trigger must exactly equal its registered delay. Receipt may equal acquisition but must strictly precede issue. Unavailable membership, nonidentical phase, late data or disqualification gives HOLD with no numeric result; malformed eligible fractions are refused. The booleans and ticks are caller attestations, not authentication; without an independent qualified record, don't promote the example to laboratory evidence. The command does not open a port, read hardware or collect receipts.

**Example.** At delays 0, 1, 2, 4 the synthetic corrected difference bands are `{0},{0},[0,1],{1}`. Either consecutive triple fits. The nonconsecutive triple (0,1,3) places the middle below the outside chord by 1/4. The whole line needs an extra 1/8 A; `a=−1/8, b=1/4` attains it. The constant-only null needs 1/2 A. An affine rejection excludes this joint explanation under its declared bounds; it does **not** establish intrinsic device memory, separate gain from the device, or rule out a mismatched fixture.

    cargo run --manifest-path rust/Cargo.toml -p clotho-cli --bin clotho -- \
      audit-iv-paired-affine-history --input examples/paired-affine-history/synthetic-query.json --out new-result.json

Outputs ending in `_cf` encode exact rationals as `[negative, [binary continued-fraction terms]]`. This extends the [two-point signed history contrast](iv_history_fixture_contrast.md) by allowing an unrestricted differential line across irregular attained delays, rather than evaluating a single first difference.
