# Sharp three-point forecasts with irrational endpoints

`clotho issue-iv-three-point-curvature-algebraic --input QUERY.json --out FROZEN.json`

`clotho score-iv-three-point-curvature-algebraic --input QUERY.json --issued FROZEN.json --observed HELD.json --out SCORE.json`

The issuer uses the [same three-point query and C² qualification](iv_three_point_curvature.md)
as the rational-only command: three exact already-received latent point
values of one undisturbed trace, an independently qualified hard curvature
cap, a registered clock, and issue strictly before the future target. This
opt-in route does not change the earlier output schema. The earlier route
still returns `nonrational_exact_endpoint` when it cannot carry an exact
root. Neither route uses future values or a fit to the three points.

## A distinguishing replay

Use the query in the [three-point example](iv_three_point_curvature.md)
but set its three readings to `[-0.5,0,0]` in event order. The numeric
two-point control remains the closed interval [−1,1] A. The three-point
support is **[−1, √2−1/2) A**. The algebraic issuer returns
`endpoints_attained=[true,false]` and the following `support_a_sqrt_r`:

```json
[
  {"a_cf":[true,["1"]],"sqrt_sign":0,"radicand_cf":[false,["0"]]},
  {"a_cf":[true,["0","10"]],"sqrt_sign":1,"radicand_cf":[false,["10"]]}
]
```

Each endpoint is `a + sqrt_sign*sqrt(radicand)`. A rational endpoint
uses sign and radicand zero. All rational components use the sign and
binary continued-fraction terms of the earlier issuer; e.g. `[true,
["0","10"]]` means −1/2. The exact `width_a_sqrt_rs` is
`a + sum(sqrt(plus_radicands))`, with a sorted list of up to two
positive radicands. Multiplicity is meaningful; the list is empty for
rational width. For example, event times `[-3,-2,0]`, target 1 and
readings `[0.25,0,0]` give (7/4−√10, −9/4+√14) and width
−4+√10+√14, with two different radicals and no approximation.

A held singleton at `0.914213562373095` A is inside the first example's
support; the adjacent binary64 `0.9142135623730951` A is above it. A
closed held band between those same two readings overlaps the forecast
but is not fully contained. Rounding the upper endpoint to either
binary64 would lose at least one of these distinctions.

## Held observation

After making the forecast, preserve the exact issued bytes and the
original query content. Record an independently qualified hard band
for the same **latent** point, not a noisy raw reading with omitted
error or a different aperture. The scorer cannot validate that physical
qualification from the JSON.

```json
{
  "schema":"clotho.iv-three-point-curvature-algebraic-observed.v1",
  "case_id":"three-equal-points",
  "signal_unit":"A",
  "target_at_s":1,
  "issued_sha256":"<compute SHA-256 over the exact bytes of FROZEN.json>",
  "qualified_held_latent_band":true,
  "available_at_s":1.125,
  "score_at_s":1.25,
  "ordered_ties":false,
  "latent_band":[0.914213562373095,0.9142135623730951]
}
```

The scorer first recomputes the canonical issue from the past query alone
and requires the frozen file to be **byte-identical**. The issued-only
`source_sha256` binds eligible input metadata and numeric binary64 bit
patterns; a changed earliest point cannot pass replay just because it
leaves the interval unchanged. Whitespace and key order in the **query**
do not change the binding. A held file must match case, unit, target and
SHA-256 of the frozen bytes. The program does not prove when a file was
created. Keep your own run log if advance publication or acquisition
order must be independently audited.

An observation requires target event ≤ actual receipt ≤ score, with
independently verified ordering for any equality. Unknown or late
receipt, missing band, unqualified observation or absent forecast
produces a named HOLD with null relation. Forecast inputs rejected by
issue eligibility and held payloads that miss the scoring gate are
not recorded as data or digests. Unknown fields (including a held
outcome in the issue query) and malformed visible values are rejected.
A held band never changes the forecast or writes to its file.

Relations use the full closed held band, not its midpoint:

| Relation | Meaning under the declared model |
| --- | --- |
| `below_support` or `above_support` | Disjoint on that side, including equality at an excluded endpoint. |
| `contained_in_support` | Every value in the held band belongs to support. |
| `overlaps_support` | Some values belong, but not the whole band. |

Neither containment nor overlap is a statistical coverage estimate or
evidence of performance on a new device, wafer or process.

## Exact comparison, not a wider interval

In the switching branch of the exact-point derivation, put
(r=1-(C^*-C)/b) and (F=M	au b). The supremum is
(P+ML-F(1+r)+2Fsqrt r); the same endpoint is carried as a rational
offset plus (sqrt{4F^2r}). Perfect squares are evaluated rationally.
The lower endpoint reflects the entire past path; it can contain a
negative root. The C² attainment flags follow the same switch and join
rules as before and are never inferred from arithmetic representability.

To compare an endpoint to a binary64 rational threshold, subtract the
threshold from its rational offset. If the offset difference and root
have the same sign no squaring is needed. Otherwise compare the square
of the rational difference with the positive radicand, keeping the
correct sign. The lower and upper comparisons are independent, so no
assumption of a shared quadratic field or rational approximation is
needed. All input values still have the earlier parsed-binary64
semantics; CF output is not a decimal error bar.
