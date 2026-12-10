# A prospective shape test for one registered I–V branch

Can all future **signed** currents rise (or stay flat) with increasing signed voltage, while the same calibrated gain and offset still explain the earlier observations? This command answers existence, not inevitability: a feasible packet can admit many nonmonotone completions as well. It uses no future measured device currents, does not fit a curve and says nothing between knots.

    clotho predict-iv-monotone-branch --input examples/iv-monotone-branch/query.json --out new.json

**Why this is a conditional question.** Jiang et al., [SISPAD 2014, §II, (1)–(4)](https://in4.iue.tuwien.ac.at/pdfs/sispad2014/SISPAD_2014_041-044.pdf), describe signed current as proportional to a hyperbolic sine in voltage at fixed filament gap. I infer a positive fixed-state slope for positive model scales; their gap also evolves with field and temperature. This does not imply monotonicity along a switching sweep. Kumar et al., [Nature Communications 8, 658 (2017), Fig. 1c](https://pmc.ncbi.nlm.nih.gov/articles/PMC5610340/), directly measured two negative differential resistance regions in current-swept NbO₂ memristors. That experiment is not a voltage-controlled nonvolatile RRAM benchmark. Neither paper validates the fixture, bounds, monotone hypothesis or output for any new device.

## Input discipline

The example is synthetic. Register one branch, coordinate order and signed polarity, the proposed nondecreasing shape, simultaneous hard bounds, matched knots and calibration transfer **before** the held observation. No taking absolute values, resorting a hysteresis loop, interpolating missing knots, borrowed opposing sweep, or post hoc choice of branch. The branch ID and provenance must be maintained by the caller; the Boolean gates are attestations, not instrument validation. Hard rectangular support for the distinct latent and reference entries means combinations inside the boxes are admitted; correlated measurement errors with further unknown restrictions are outside the exactness claim.

Gain is positive; offset, currents and reference boxes can be signed. Every scalar measurement is a rational pair of signed 64-bit integers with strictly positive denominator. Prior inputs (3–24 distinct voltages) have measured device, reference and latent hard bands; the registered 3–32 future knots have only reference and latent bands. Future fields do not accept a device observation. All voltages and IDs must be distinct throughout; knot voltages must strictly increase *as supplied*. Use one previously qualified clock: calibration ready < earlier acquisition ≤ receipt < issue < first future acquisition; registered future bounds must be available strictly before issue. An unqualified branch, missing packet, roster shorter than three, or ineligible clock returns a nonnumeric HOLD. Malformed active bands, extra fields or aliases are input errors. The bounds, not the software, must denote the same instrument range, path, sign convention, state protocol and units.

## Exact set and witness

At gain g and offset b a future current ranges from lᵢ(g)+b to uᵢ(g)+b, where lᵢ(g)=Lᵢ,lo+gRᵢ,lo and uᵢ(g)=Lᵢ,hi+gRᵢ,hi. For an earlier measured D band, impose

    Dlo − Lhi − g Rhi ≤ b ≤ Dhi − Llo − g Rlo.

Together with the original offset interval these give a lower and upper envelope. Requiring every lower offset line ≤ every upper line yields the exact calibration gain interval, not a rectangular approximation.

For fixed (g,b), there is an ordered selection **if and only if** lᵢ(g) ≤ uⱼ(g) for every i<j. Necessity follows from Dᵢ≤Dⱼ; sufficiency follows by choosing Dⱼ=b+max(l₀(g),…,lⱼ(g)). The common offset cancels from each order constraint, but it is *not* independent of gain under earlier observations. Intersect the calibrated range with these one-dimensional affine halfspaces; closed isolated points count. At an attained D, choose L=max(Llo,D−b−gRhi) then R=(D−b−L)/g. These values witness the original boxes, not only their interval sums.

Returned `calibrated_gain_cf`, `adjacent_gain_cf` and `gain_cf` separate the prior, neighbor-only relaxation, and exact result. On a feasible result the **entire joint subset** is g within `gain_cf` and max of `offset_lower_lines` ≤ b ≤ min of `offset_upper_lines`, evaluated at that same g. A line represents intercept + slope × g. Both gain endpoints have a constructive full branch and prior-row witness; endpoint offsets are not separate projections. Exact numbers encode sign and binary simple-continued-fraction terms. `incompatible_calibration` is distinct from `incompatible_shape`; the latter may still have nonempty adjacent-only support. Neither incompatibility diagnoses a physical mechanism.

The example's priors require b=1−g with g∈[1,3]. Future unoffset intervals are g−1, [−4,4], and 2−g. Both neighbors work throughout [1,3], but the two endpoints jointly require g≤3/2. At g=3/2, b=−1/2, all three currents can equal zero. Replacing the first and last by fixed 1 and 0 while leaving a broad middle admits each neighbor separately yet **no** ordered branch. These are synthetic identifiability examples, not held-device validation, measurement uncertainty coverage, or evidence of an accuracy improvement.
