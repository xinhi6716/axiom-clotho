# Future point forecasts, buffered decisions, and finite ADC codes

See [joint owner calibration and forecast-directed codes](RUST_JOINT_OWNER_CALIBRATION.md) for same-owner rank calibration and the shared-offset extension.

These are three different observation contracts. A narrower interval under
one contract is not automatically a better live forecast under another.
The examples below are synthetic hard-bound checks, not semiconductor
device accuracy claims.

## Strictly future target point

`clotho plan-iv-future-prefix --input query.json --out plan.json`
locks a qualified hard-rate model before the target event. The entire
exact prefix must be physically consistent and available by planning.
The right endpoint is an independently known boundary condition. A value
learned by measuring the future endpoint is ineligible. Specify exactly
one of `endpoint_value_v` or a separately qualified closed
`endpoint_band_v:[lo,hi]`; the latter permits different right endpoints
in the endpoint witnesses. The probe event
and forecast issue are both strictly before the target event. The
precommitted probe may be usable even if delivery is not guaranteed; then
the reported guaranteed width still includes non-informative nonarrival.

```json
{
  "schema": "clotho.iv-future-prefix-query.v1",
  "plan_at_s": 2,
  "issue_at_s": 2.875,
  "target_at_s": 3,
  "endpoint_at_s": 4,
  "endpoint_value_v": 3,
  "endpoint_prior_available_at_s": 0,
  "rate_v_per_s": 1,
  "external_endpoint_prior": true,
  "assumptions_qualified": true,
  "qualified_clock": true,
  "ordered_ties": true,
  "noninformative_missing": true,
  "prefix": [
    {"event_at_s":0,"value_v":0,"available_at_s":0},
    {"event_at_s":1,"value_v":1,"available_at_s":1},
    {"event_at_s":2,"value_v":2,"available_at_s":2}
  ],
  "probe": {
    "id":"probe","event_at_s":2.75,"error_v":[-0.0625,0.0625],
    "latest_available_at_s":2.875,"may_drop":false,"same_clock":true
  }
}
```

Even the complete exact past z(t)=t through t=2 leaves z(3) in [2,3].
Two one-sided paths after the last pin can have slopes (0,1) and (1,0).
Receiving the registered earlier probe with error 1/16 gives sharp
worst width 5/8 instead of 1. Before the strict time gate the same
precision does not guarantee a reduction. With cold width W, rate R,
probe event p, target T and additive error span E, the on-time
worst width of the stated model is min(W, 2R(T−p)+E). Unknown or late
delivery does not turn the hypothetical on-time gain into a guarantee.

Use `issue-iv-future-prefix --prediction plan.json --input receipt.json
--out issued.json` with `schema:clotho.iv-future-prefix-receipt.v1`,
the exact plan SHA-256 (field `plan_sha256`), and either `receipt:null`
or `receipt:{id,event_at_s,available_at_s,same_clock,report_v}`.
An unqualified, foreign or late packet cannot narrow the frozen prior
or place its report value in the output. Receipt attestation remains an
external premise; the hash binds plan bytes, not instrument provenance.

## One bit, then one buffered access

`plan-iv-adaptive-buffered-fusion` compares a scout bit followed by one
selected read against the best fixed pair, whose two full analog values
are allowed. All alternatives must already be buffered and available,
without looking at their contents before choosing. It cannot justify
ordering a different past physical probe.

Use schema `clotho.iv-adaptive-buffered-fusion-query.v1`, fields
`caps_v,end_change_v,target,target_offset_v,threshold_v`, exactly three
`rows` with `id,coefficients,raw_offset_v,error_v` (scout first), and
qualifications `buffered_available_no_peek,independent_cartesian_errors`.
At the threshold either closed bit is possible. The two extremal paths
may have different scout analog values, but they must give the same bit
and one common report from the selected second operator.

Synthetic example: four unit-capped increments with total change 3,
deficits eᵢ=1−dᵢ. Target e₂+e₄. Scout A=e₃+e₄, alternatives
B=e₂+e₃+e₄ and C=e₄. Compare A against 1/2; choose B on LOW, C on HIGH.
The worst target width is 1/2 versus 1 for every fixed full pair, at the
same access count. For ±1/16 errors on the scout and second reads the
adaptive width is 11/16, not 1/2.

## Finite codebook, not nominal resolution

`design-iv-finite-adc-codebook` takes schema
`clotho.iv-finite-adc-codebook-query.v1`, the usual pinned
`caps_v,end_change_v,target,target_offset_v`, qualification
`qualified_exhaustive_closed_relation`, and `books` of
`{id,coefficients,raw_offset_v,error_v,codes}`. Declaring the numeric
alphabet alone is not enough. A code y with error window [l,u] covers
the analog preimage [y−u,y−l]. Overlap or boundary ties can produce either
compatible code. Analog support must be completely covered; otherwise
there is no claimed worst diameter. Joint code combinations are checked
on the same original path; keep impossible tuples marked, not filled.

Example with analog x in [0,1]: A has codes {0,1} and ±1/2 hard error;
B has codes {−1/4,1/2,5/4} and ±3/8. An arbitrary real report model prefers B
(width 3/4 rather than 1); the complete finite codebook prefers A
(1/2 rather than 3/4). Together only four of six code tuples are possible,
and the exact worst width is 3/8. This does not identify the bin edges,
clipping or deterministic tie rule of a real instrument.

All exact outputs use the binary-term continued-fraction encoding
described in [joint reference calibration](RUST_FINITE_REFERENCE_FUSION.md).
