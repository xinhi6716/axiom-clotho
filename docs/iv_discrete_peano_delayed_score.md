# Compare one delayed finite-aperture measurement with its original forecast

This is a scorer, not a predictor update. It tests one closed hard band for
the **latent signal mean at the originally registered operator**. A noisy
raw current or voltage is not automatically a hard point for that latent
quantity. If a defensible hard band or the trace/clock identity is unknown,
leave it unqualified: the result is HOLD, not a hit or a miss.

## Before receiving the target

Use the [finite-aperture issuer](iv_exact_overlapping_apertures.md) with
`--bind-query true`, then archive **both original files** before the first
future target atom. The query has only the two past readings; the future
operator contains times and weights, no reading. Example on synthetic data:

```shell
cat > query.json <<'JSON'
{
  "schema":"clotho.iv-discrete-peano-query.v1","case_id":"teaching-open","signal_unit":"A",
  "issue_at_s":2.5,"operators_available_at_s":-3,"bounds_available_at_s":-3,
  "received_at_s":[0.75,2.125],"qualified_clock":true,"ordered_ties":false,
  "operators_qualified":true,"independent_bounds_qualified":true,
  "windows":[{"kind":"discrete","samples":[[-0.5,1],[0.5,1]]},
             {"kind":"discrete","samples":[[-1,1],[1.5,4]]},{"kind":"point","at_s":3}],
  "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]
}
JSON
clotho issue-iv-discrete-peano --input query.json --bind-query true --out issued.json
```

An issued v2 file commits to the SHA-256 of the **raw query bytes**,
including whitespace. The unspecified/default mode still emits the
existing v1 format. V1 lacks a commitment to the particular operator;
it remains readable but cannot retroactively be scored as a bound v2 issue.
A v2 HOLD has no query hash or numbers derived from unavailable readings.

## After the registered target completes

Supply the achieved operator on the same trace, the receipt time on the
same qualified clock, a score cutoff, and either an exact point `[x,x]` or
an ordered, **unclipped** closed band `[lo,hi]`. For the synthetic example
the following template intentionally places the observed point at an
*open* upper bound. The shell uses `sha256sum` and `jq` to bind the inputs;
the native product requires neither.

```shell
jq -n --arg q "$(sha256sum query.json | cut -d' ' -f1)" \
      --arg p "$(sha256sum issued.json | cut -d' ' -f1)" '{
  schema:"clotho.iv-discrete-peano-observed.v1", case_id:"teaching-open", signal_unit:"A",
  query_sha256:$q, prediction_sha256:$p, target_window:{kind:"point",at_s:3},
  same_trace_qualified:true, clock_qualified:true, hard_band_qualified:true,
  received_at_s:4, score_at_s:5, observed_band:[2.125,2.125]
}' > held.json
clotho score-iv-discrete-peano --query query.json --prediction issued.json \
       --input held.json --out score.json
```

The correct relation here is `above_support`: the open upper limit 17/8 is
not attained in the qualified C² class. Changing the observed band to
`[2,2.125]` gives `overlaps_support`, **not** full containment. A scalar
observation at a *closed* upper limit, such as 7/4 in the companion example
in the issuer guide, is `inside_support`.

For endpoints not exactly representable in binary64, use `observed_band_cf`
instead of `observed_band`. Example: `[[false,["0","11"]],[false,["0","11"]]]`
is the point **+1/3**, expressed as a sign flag and simple continued-fraction
coefficients in binary. Equality is exact, not tolerance based. Binary64
input means the parsed binary64 values (e.g. numeric 0.1 is *not* rational
1/10). Nonzero decimal underflow, reversed bounds, negative encoded zero,
noncanonical CF terms, and supplying both encodings are rejected. Files
are bounded to 1 MiB and outputs must not already exist.

## What is checked

* Both original, unmodified files must match the observed packet's raw hashes.
  The scorer then reissues from the query alone and compares the canonical
  result byte for byte with the supplied forecast. Rehashing an edited bound
  or substituting a different original query is not sufficient.
* Case and signal unit must match. The full target atom times and exact
  normalized positive weights must match. A different window with merely the
  same centroid, variance or forecast is rejected; multiplying all weights
  by the same positive factor preserves the operator. A point and a
  one-atom normalized window at its exact time are equivalent. Continuous
  windows are not accepted.
* The issuer precedes **every** target atom. The target is complete by the
  declared receipt, which is available by the score cutoff. Equality at
  issue/target start is never allowed. Equal finish/receipt or receipt/score
  times pass only when the source and delayed packet **both** set
  `ordered_ties:true` with independently established event order.
* `clock_qualified` means the original issue and delayed event times are
  externally supported and comparable; `same_trace_qualified` includes
  unchanged device/signal, acquisition semantics and signal path;
  `hard_band_qualified` concerns the latent mean on that path. Do not infer
  any such condition from file dates or fill the fields from a nominal
  sweep schedule. In a live system retain a trusted before-target issue
  record and original acquisition metadata. SHA-256 alone does **not**
  authenticate authorship or time and cannot detect a forged complete history.

`below_support` / `above_support` means the two sets are disjoint.
`inside_support` means **every** value of the independently justified
observed band is in the prediction. `overlaps_support` means some but not
all are in it. Both bands, the issued endpoint bits, and the delayed
packet's raw SHA-256 are returned for a numerical score. No intersecting
band is silently trimmed to make it fit. Missing or unqualified evidence
produces `status:"hold"` with a reason and null numeric fields, never
`inside_support`. Schema, identity, byte or qualified-payload violations
fail without creating a score file. No result measures empirical coverage,
device performance, clock synchrony, or the correctness of the curvature cap.

**Why v1 cannot be upgraded after observing the outcome:** take past points
at 0 and 1, unit curvature cap, zero readings/errors. Two distinct future
operators, `[(2,1),(4,1)]` and `[(2.5,4),(5,1)]`, both have mean 3,
variance 1 and closed support [−7/2,7/2]. Their **entire** v1 output
is identical. A later statement of which one was measured cannot create an
earlier commitment. By design, scoring either unbound file returns HOLD.
