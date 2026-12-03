# Bound the signed weighted mean of voltage times current

Run `python tools/audit_weighted_mean_power.py evidence.json` with independently established ranges and identical **nonnegative normalized weighting** for both marginal means. This one-receipt arithmetic tool does not infer a common weighting from a joint row, a shared timestamp, a common aperture envelope, or an instrument setup. Do not use it if the evidence cannot establish the same weighting of the underlying simultaneous voltage/current pair. The reported mean is not thermal dissipation, mean absolute power, peak power, energy or a hardware compliance quantity.

```json
{"weighting":"DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED","voltage_v_range":["1","3"],"current_a_range":["1","3"],"mean_voltage_v":"2","mean_current_a":"2","max_abs_signed_mean_power_w":"4"}
```

Both marginal means are 2. Under equal weighting of two instants, aligned endpoint values give signed mean power 5 W; opposed endpoint values give 3 W. The product of the reported means is 4 W in both. The exact envelope is [3,5] W, so an absolute signed-mean bound of 4 W is **not guaranteed**. This differs from the tagged-export CLI's magnitude of the product of two recorded numbers.

For positive-range widths normalize to X,Y in [0,1] with means p,q; the bilinear inequalities give max(0,p+q−1) ≤ E[XY] ≤ min(p,q). Combine with the constant and linear pieces from rescaling to V and I. Each bound is attained by a suitable law on the four corners with the fixed means (not necessarily by a particular known finite weighting or physically admissible trajectory). A constant marginal collapses the interval. See [McCormick (1976)](https://doi.org/10.1007/BF01580665) for the convexification context; the formula here follows directly from the pointwise inequalities. For instruments, [EasyEXPERT Ed.5 §4-66](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=360) distinguishes integration from measurement overhead, not matching waveform weights.

All inputs are exact decimal strings and output uses exact rational strings. Omitting the optional bound reports the envelope only. Exit 0 for an envelope or guaranteed limit, 1 for indeterminate or every compatible law violating, and 2 for invalid input. Mixed compatible laws are not a guarantee, even if the product-of-means baseline is below the threshold.
