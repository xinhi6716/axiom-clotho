# Fifth-point fixture forecast with uncertain, distinct rates

**Question.** Two offset-corrected reference readings of the same load were
acquired at ticks 0 and 2. What signed fixture value is possible at tick 4,
before a fifth-point DUT or reference reading arrives? The two decay ratios
need not be identified: independently qualified, disjoint, closed hard bands
suffice. For the [synthetic query](examples/iv_banded_two_mode_reference.json)
the resulting fifth-point term is strictly positive even though the
independent-coefficient calculation crosses zero.

```sh
clotho predict-iv-banded-two-mode-reference --input docs/examples/iv_banded_two_mode_reference.json --out NEW.json
```

## Model, calculation and attainability

Let the same signed fixture loading give `R_k=A r^k+B s^k` at all three
registered points. A and B can have either sign; they are the **same** A and B
at ticks 0, 2 and 4 within a realization. There is no free additive intercept.
The signal can be current (A) or voltage (V), but may not change unit or plane
within a packet. The independently calibrated ratios are dimensionless *per
one clock tick*, not per gap between the readings. Assume a joint rectangular
support in `(r,s,R0,R2)`, with disjoint closed rate bands strictly inside
`(0,1)`. This is a hard feasibility assumption, not statistical independence.

Write `a=r²`, `b=s²`. The same two monitors yield

```text
A = (b R0 − R2)/(b − a)      B = (R2 − a R0)/(b − a)
R4 = (a+b) R2 − ab R0 = A a² + B b² .
```

The inverse exists for **every** choice in the Cartesian box because its rates
are disjoint. Squaring preserves each rate interval, and the recurrence is
affine in each of its four coordinates separately. Its two extrema therefore
occur among the 16 box corners. Its image is the entire closed interval, not
just corner values: a continuous real function on a compact connected box has
a connected compact image. Both returned boundary witnesses specify
`(r,s,R0,R2,A,B,R4)` in original label order. Two different parameter
realizations at different boundaries are intentional.

The comparator retains identical monitor bands and the **exact individual**
ranges of `u=a+b`, `v=ab`. It relaxes only the requirement that the same
`a,b` generate both `u` and `v`. It optimizes `u R2 − v R0` on that
independent box, handling positive, zero and negative readings. It is a
superset, not necessarily strictly wider. It cannot be interpreted as a
second fixture model or as a pair of realizable witnesses.

**Worked synthetic case.** With `R0=1`, `R2=1/4`, `r∈[1/4,1/2]` and
`s∈[5/8,3/4]`, physical support is **[1/16, 31/256]**, versus
**[−7/256, 183/1024]** after coefficient independence. At the lower boundary
`r=1/2,A=1,B=0` works for every allowed s; the returned witness chooses
one. At the upper boundary `r=1/4,s=3/4,A=5/8,B=3/8`. These arithmetic
possibilities do not constitute measured RRAM or hardware evidence.

## Query and refusal rules

The command requires a fresh output filename. The example is a complete query:
signed rational input is `[numerator,positive_denominator]` with i64 limbs.
Outputs ending in `_cf` are exact: `[negative,[binary_cf_terms...]]` encodes
the sign plus the ordinary finite simple continued fraction of the absolute
value. The independent interval and witness arrays are in lower, upper order.

Use the command only for offset-corrected, common-load, common-amplitude
**point** readings on a known achieved clock. Rates, model and joint hard
support must already be justified; calibration freezes before the first read.
Each acquisition must land exactly at `origin + tick × spacing`; each receipt
is at or after its acquisition and strictly before issue; issue is strictly
before tick 4. There is no extrapolation from a settling aperture or permission
to fit rates from the same two readings.

Unknown/false qualifications, repeated acquisition IDs, unavailable readings
or rates, late receipts, an unsupported grid, or overlapping/touching rate
bands return HOLD with null supports and witnesses. Overlap is unsupported even
when some rate pairs in the overlap case would be distinguishable. Labeled
bands may appear in either order. Malformed active fractions, descending
bands, non-decaying rates or extra query fields are invalid. Do not assert a
Cartesian support for shared reference calibration errors or correlated
calibrated rates; do not silently turn averages into points. This command
does not measure a future DUT, de-embed an unknown offset, identify a
physical mechanism, or authenticate calibration records or timestamps.
