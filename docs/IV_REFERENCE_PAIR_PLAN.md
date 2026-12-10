# Choose two prior reference reads before a fifth-point fixture forecast

```sh
clotho plan-iv-two-mode-reference-pair \
  --input examples/two-mode-reference-plan/unequal-noise.json --out new-plan.json
```

Pick the pair that minimizes the **worst possible halfwidth of the additive fixture term**, not of the future DUT current. The two distinct known fixture rates, shared offset-corrected monitor/loading and per-slot absolute hard errors must already be calibrated independently. The unknown signed amplitudes are otherwise unrestricted. No fitted detector, raw readings, or target labels enter this plan.

For each eligible pair at ticks `i<j`, solve the two nonsingular equations
`w_i r^i+w_j r^j=r^4`, `w_i s^i+w_j s^j=s^4`. Therefore the exact projected halfwidth for a simultaneous Cartesian error box is `|w_i|e_i+|w_j|e_j`. Both endpoints are attained by signed corners, and the formula does not pretend that repeated measurements reduce deterministic hard error. Every eligible pair and all minimizers are retained, alongside the latest eligible pair and the best among those using tick zero. Candidate order is independent of input row order; indices are zero-based. Rationals on input are `[i64 numerator, positive denominator]`; output fractions use sign and binary continued-fraction terms.

A slot is eligible only when enabled, strictly after the as-of time, and its latest allowed receipt strictly precedes the registered tick-4 acquisition. Exact ties in cost are not broken by a floating tolerance. A plan is conditional on the caller's timing and transfer assertions, not a receipt or a claim that acquisition happened. Distinct slots and IDs are required. Holding fewer than two useful slots returns an explicit HOLD with the failed schedule reasons; unverified calibration returns no numeric plan. The output cannot check actual clock, trigger, transfer, simultaneous-box assumptions, or whether later measurements were applied.

Synthetic negative control for an “always read earliest” rule: rates `1/4,3/4` and equal widths 1 select (0,2) at `169/256`; with widths `[32,1,1,1]`, (1,3) wins at `217/256`, while the best tick-zero pair gives `107/104`. Four distinct eligible acquisition slots, two reads, identical target. This is a measurement design rule, not device-level validation or an instruction to operate the lab.
