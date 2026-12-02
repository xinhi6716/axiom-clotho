# LINEAR capture timestamp grid check

The [EasyEXPERT User's Guide Vol. 1, Edition 5, printed 4-18–4-19](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=312) relates returned linear-sampling time to configured hold, nominal interval, data index, sampling opportunities consumed during measurements, and the ADC integration-start delay. Its example returns 10 ms and 30 ms for indices 1 and 2 even with a 5 ms nominal interval. Checking that every exported timestamp is precisely one interval apart can incorrectly discard compatible data. Assuming the nominal times instead can obscure dropped opportunities. The time origin is the Base-to-Source transition for that capture.

Run `python tools/audit_linear_sampling_time_grid.py receipt.json` for one LINEAR capture with contiguous indices beginning at 1. Example:

```json
{"mode":"LINEAR","hold_s":"0.01","interval_s":"0.005","integration_delay_s":["0","0"],"points":[{"index":1,"time_s":"0.01"},{"index":2,"time_s":"0.03"}]}
```

The example assumes zero integration lag only for clarity. In practice, supply independently justified bounds for the lag and account for timestamp precision separately before using this exact-decimal check. A point's model is time = hold + interval × (index − 1 + cumulative hidden slots) + lag, where hidden slot count is a nonnegative, nondecreasing integer. Lag may vary within the declared bounds by point. The tool finds the exact feasible range at each position under the whole capture's shared ordering constraint.

Exit 0 means compatibility with this limited model, 1 means incompatible (first conflicting prefix), and 2 means invalid or unsupported input. Compatibility does not establish true slot count when ambiguous, acquisition protocol, signal quality, or the duration/end of integration. Do not apply across separate captures, to logarithmic sampling, or to timestamps with unknown time origins.
