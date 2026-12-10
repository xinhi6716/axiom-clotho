# Compare delayed readings of the same registered two-acquisition contrast

The [issuer](iv_discrete_peano_contrast.md) predicts **later-centroid
acquisition mean minus earlier-centroid acquisition mean** on one qualified,
undisturbed trace. The labels refer to registered slots, not the order in
which complete readings are delivered. This scorer compares the same contrast
with a post-target hard band. Two separately possible reads can fail together.

## Before any future target sample

Use the opt-in binding and archive the exact bytes of both files.

```sh
cat > query.json <<'JSON'
{
  "schema":"clotho.iv-discrete-peano-contrast-query.v1",
  "case_id":"teaching-pair","signal_unit":"V",
  "issue_at_s":0.5,"operators_available_at_s":-2,"bounds_available_at_s":-2,
  "received_at_s":[-0.75,0.25],"qualified_clock":true,"ordered_ties":false,
  "operators_qualified":true,"independent_bounds_qualified":true,
  "windows":[{"kind":"point","at_s":-1},{"kind":"point","at_s":0},
             {"kind":"point","at_s":1},{"kind":"point","at_s":2}],
  "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]
}
JSON
clotho issue-iv-discrete-peano-contrast --bind-query true --input query.json --out issued.json
```

The third and fourth operators register the future contrast; they contain
no future reading fields. The opt-in v2 issue commits to the raw query
SHA-256, including whitespace. A v2 issue HOLD never hashes unqualified
readings. Existing v1 issues remain reproducible, but lack the ex-ante
query commitment and cannot be scored. Adding a hash after seeing the
readings does not make an older forecast prospective.

## After both results are delivered

Declare the actual normalized operators, register their two receipts on the
same independently qualified clock, and state the cutoff at which this
score is computed. Measurements must match the original two operators,
full atom times and normalized weights; same centroid/variance alone is not
enough. Every atom in each operator must be strictly after issue. Each
operator must finish by its own receipt, and each receipt must be available
by the score cutoff. Either receipt may arrive first. The default is
strict time order. Recorded same-timestamp ordering requires
`ordered_ties:true` in **both** original query and delayed packet; this
does not waive strict target start after issue. Every identity/qualification
flag is supplied externally. No clock, origin, source or measurement
attestation is inferred from hashing files.

Synthetic example: `[-1,-1]` is a valid individual point at time 1 and
`[2,2]` is a valid individual point at time 2, but they would require
incompatible common trajectories. The shell uses `jq` and `sha256sum`
to populate the packet; the scorer has no dependency on either command.

```sh
jq -n --arg q "$(sha256sum query.json | cut -d' ' -f1)" \
      --arg p "$(sha256sum issued.json | cut -d' ' -f1)" '{
  schema:"clotho.iv-discrete-peano-contrast-observed.v1",case_id:"teaching-pair",signal_unit:"V",
  query_sha256:$q,prediction_sha256:$p,
  target_windows:[{kind:"point",at_s:1},{kind:"point",at_s:2}],
  received_at_s:[1.25,2.25],score_at_s:2.5,
  same_trace_qualified:true,clock_qualified:true,
  evidence:{kind:"latent_hard_pair",qualified:true,bands:[[-1,-1],[2,2]]}
}' > held.json
clotho score-iv-discrete-peano-contrast --query query.json --prediction issued.json \
       --input held.json --out score.json
```

The observed difference is the point +3: `relation:"above_support"`
against the common-trace interval [−2,2], but
`independent_relation:"inside_support"` against [−4,4], so
`incremental_contradiction:true`. Both comparisons use exactly the same
delayed packet and are conditional on the original model and hard bounds.
No result establishes hardware performance, statistical coverage, validity
of the hard curvature cap, or a common witness for the two original bands.

## Evidence modes (no inferred correlation)

* **`latent_hard_pair`**: `qualified:true` says that both latent acquired
  means are known to be in their own closed bands, simultaneously. The second
  band minus the first is `[late.lo−early.hi, late.hi−early.lo]`. This is
  a valid outer set even for dependent errors. It need not be sharp when the
  observations are coupled. No independence assumption or narrowing is made.
* **`reported_pair_with_joint_error`**: `bands` are hard intervals for the
  two *raw reports*, not true latent means. Provide
  `error_difference_qualified:true`, `error_available_at_s`, and
  `error_difference:[lo,hi]` for the independently qualified hard bound
  on `(late report−late latent)−(early report−early latent)`. The bound
  and its applicability to this same two-read pair must be documented
  independently, and it must be available at the cutoff. The scorer subtracts
  its upper endpoint from the raw difference's lower endpoint, and its lower
  endpoint from the raw difference's upper endpoint. No read error is
  implicitly independent; no common offset is implicitly canceled. A reused
  instrument or shared file does not justify the band `[0,0]`. To reuse
  independent metrology of the two errors without assuming cancellation,
  supply a justified bound on their difference (the Cartesian outer band is
  always safe if both original hard bounds apply simultaneously). Do not
  estimate or choose this bound by comparing with the forecast.

For either mode, `bands` has two slots in registered order, each a closed
pair of endpoints; a point repeats its endpoint. Use finite binary64
values or exact signed continued fractions with the same syntax as the
forecast: `[[false,["0","11"]],[false,["0","11"]]]` is the exact point 1/3.
The supported exact observed transport inherits the product bounds of 4096
terms and 8192 binary coefficient digits per endpoint. The difference is
computed in exact rationals; even subtraction beyond the binary64 range
has no float saturation. The independent baseline is the model's
marginal-difference interval, not a claim about the observation errors.

A band with no common point is `below_support` or `above_support`; equality
at an unattained endpoint is disjoint unless another point of the band
lies within support. `inside_support` means the entire outer contrast band
fits; `overlaps_support` means only part fits. Neither means that the two
separate bands admit a common trajectory. The output preserves submitted
bands, the untrimmed observed contrast, separate raw difference and error
band when applicable, and both issued supports with endpoint flags.

Only the original query and issue hashes are compared, then the issue is
replayed byte-for-byte without access to the held values. A replayed
digest alone does not prove when, where, or by whom the files were created;
use an authenticated premeasurement archive or equivalent audit trail in
live work. Missing, unavailable or unqualified material yields HOLD with
null numeric fields, not a manufactured hit or miss. A mismatched identity,
byte digest or malformed qualified band is rejected without writing a
result. Files are capped at 1 MiB and outputs must not already exist.
