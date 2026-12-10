# Condition an I–V forecast on one attained read

`condition-iv-attained-read` answers **what the future signed weighted current summary can still be, given this actual probe report**. In contrast, `plan-iv-minimax-next-read` ranks alternative probes *before* any report arrives. A surprisingly informative conditional report is not a guarantee for other reports.

From the repository root, with a built `clotho` on PATH:

```sh
e=examples/attained-read-conditioning
clotho condition-iv-attained-read --plan "$e/synthetic-plan.json" \
  --seal "$e/synthetic-seal.json" --input "$e/synthetic-read.json" \
  --receipt "$e/synthetic-receipt.json" --out new-forecast.json
```

The synthetic reference is 2, latent term 0, gain in [1,2], offset in [0,1], and the signed report-minus-true error is in [−1/10,1/10]. An actual report of 11/5 limits the registered target difference to [1,23/20], compared to [1,2] without the read. The true probe can be realized with one gain, offset, local reference, latent term and reporting error; each bound supplies such a witness plus all target values and a completion of each earlier calibration row. Different endpoints may have different witnesses. No held target or physical instrument is accessed.

**Contract.** Record the plan and its byte hash with a separately trusted seal before the probe window. Record the actual signed report on the registered case, chain, probe and exact voltage. The independent receipt must bind the hashes of that report and plan. `registered ≤ seal < window start ≤ acquisition ≤ window end < final issue < target`; also `acquisition < receipt < final issue`. Each early calibration row satisfies `acquired ≤ received < registered`. Ticks share a declared clock. Fields are closed schemas; modifying whitespace changes the hash. Read voltages compare as exact rational values, not JSON spellings. Caller qualification requires the same independently calibrated affine transfer across rows and the future target, a matched nondisturbing probe, achieved routing and timing, independently registered weights and a simultaneous hard-box uncertainty model. Hashes bind bytes, not electrode identity, provenance or wall-clock truth. The CLI neither generates a trusted seal nor proves laboratory qualification.

Omit both read and receipt for an explicit unscored `hold_missing_read`. Late or mismatched evidence produces HOLD, not a narrow forecast. Tampered hashes, malformed eligible inputs and unknown fields are refused without creating output. A contradictory report returns `read_incompatible` with the prior-only comparator and no conditioned forecast. Contradictory prior rows return `prior_incompatible`; no target support is issued. Review that diagnostic rather than treating an impossible report as a perfect prediction. The true target remains unobserved throughout.

**Sharpness.** At one common calibration p=(g,b), g>0, a report y belongs to the closed interval [Llo+gRlo+b+elo,Lhi+gRhi+b+ehi]. Intersect the calibration polygon with both halfplanes. For each signed target weight, choose the conditional high or low endpoint according to its sign; this makes the upper and lower weighted sums affine in p. Their extrema occur at vertices of the sliced polygon, including a line or point. This identifies the complete interval because the lifted constraints are convex when reformulated in terms of per-knot reported currents. Sharpness assumes probe, target and row nuisance boxes vary independently **conditional on p**. With an unmodeled common error, acquisition-dependent disturbance or state change this is at best a relaxation and may be inapplicable if the declared marginal bands fail.
