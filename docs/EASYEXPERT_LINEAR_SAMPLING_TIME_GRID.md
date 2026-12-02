# LINEAR capture timestamp grid check

The [EasyEXPERT User's Guide Vol. 1, Edition 5, printed 4-18–4-19](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=312) relates returned linear-sampling time to configured hold, nominal interval, data index, sampling opportunities consumed during measurements, and the ADC integration-start delay. Its example returns 10 ms and 30 ms for indices 1 and 2 even with a 5 ms nominal interval. Checking that every exported timestamp is precisely one interval apart can incorrectly discard compatible data. Assuming the nominal times instead can obscure dropped opportunities. The time origin is the Base-to-Source transition for that capture.

Run `python tools/audit_linear_sampling_time_grid.py receipt.json` for one LINEAR capture with contiguous indices beginning at 1. Example:

```json
{"mode":"LINEAR","hold_s":"0.01","interval_s":"0.005","integration_delay_s":["0","0"],"points":[{"index":1,"time_s":"0.01"},{"index":2,"time_s":"0.03"}]}
```

The example assumes zero integration lag only for clarity. In practice, supply independently justified bounds for the lag and account for timestamp precision separately before using this exact-decimal check. A point's model is time = hold + interval × (index − 1 + cumulative hidden slots) + lag, where hidden slot count is a nonnegative, nondecreasing integer. Lag may vary within the declared bounds by point. The tool finds the exact feasible range at each position under the whole capture's shared ordering constraint.

Exit 0 means compatibility with this limited model, 1 means incompatible (first conflicting prefix), and 2 means invalid or unsupported input. Compatibility does not establish true slot count when ambiguous, acquisition protocol, signal quality, or the duration/end of integration. Do not apply across separate captures, to logarithmic sampling, or to timestamps with unknown time origins.

The exact min/max in `hidden_slots_between_first_and_last` count only skipped opportunities between the first and last **visible** samples. It excludes pre-first and post-last opportunities; a one-point capture reports zero for both bounds. These are not measurements.

## Check an independently attested capture count

Optionally add `"completion":{"configured_samples":5,"attested_acquired_samples":2,"termination":"EARLY_OR_UNKNOWN"}` to the example when an independent native acquisition record supports that acquired count. Use `SAMPLE_LIMIT` only when that termination reason is independently known. The [guide, printed 4-19](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=313), describes termination at the configured count, but also at a stop event, a user stop, instrument emergency or interlock, and a time cap for LINEAR intervals below 2 ms.

The audit rejects a valid-looking exported prefix if its row count differs from that separately attested acquired count. It rejects any acquired count above the configured count and rejects a short acquired count if termination is declared `SAMPLE_LIMIT`. A short but intact roster is reported as `MATCHES_ATTESTED_SHORT_COUNT`; this does not diagnose why sampling stopped. Do not derive the independent count from the export being checked, fill absent rows using scheduled slots, or treat a count match as proof of the capture's provenance or content. The tool does not verify the native attestation itself, and handles only nonempty captures.

Use `LINEAR_TIME_LIMIT` only when independent acquisition evidence specifically identifies the sub-2 ms LINEAR measurement-time rule. The audit rejects that reason at exactly 2 ms or above (`TERMINATION_INCOMPATIBLE` if the counts agree). With a completion receipt, `linear_time_limit_applicable` and `linear_time_limit_s` describe the configured rule; the budget is an exact rational string in seconds (for example, `"19/1000"` for 1.9 ms × 10), or null when the rule does not apply. Neither the visible row count nor the last time reported for ADC integration start proves the termination reason or measures total acquisition duration.

## Check a separately recorded Classic B1500 setup

If the setup and active measurement-channel count were independently captured, optionally add:

```json
"classic_b1500_setup":{"measurement_channels":2,"configured_samples":50000,"all_high_speed_adc":true,"uses_spgu":false}
```

The [B1500 Classic rules in the EasyEXPERT guide, printed 4-16–4-17](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=310) are tested with exact decimals. A fast interval is strictly below 2 ms, on a 10 µs grid, at least 100 µs plus 20 µs per additional **measurement** channel, and requires high-speed ADCs without SPGU. Otherwise the supported grid is 2–65,535 ms at 1 ms steps. Each uses a per-channel sample cap of floor(100001 divided by the number of measurement channels). Nonnegative Hold is checked on 10 ms increments up to 655.35 s; negative Hold is permitted only in the fast regime, from −90 ms to −0.1 ms on 0.1 ms increments. Here a negative timestamp can be consistent with sampling before the Source transition.

An incompatible declared setup returns exit 1 even if the model fits all timestamps; malformed or incomplete settings return exit 2. If a completion receipt is supplied, its configured count must agree. This is a documented-setting consistency check, not instrumentation, setup authentication, or a universal specification for B2900/other platforms. Omitting it leaves the capture-local timestamp audit unchanged. Unlike the separate research preflight for planning nominal standard-interval captures, this checks a declared setup against the actual receipt without inferring hardware settings or physical timing.

## Require every visible integration aperture to fit inside a local window

If both the allowed window and independently justified bounds are in the **same capture-native time basis**, add, for example:

```json
"aperture_gate":{"time_basis":"CAPTURE_NATIVE","window_s":["0","1.005"],
                 "start_error_s":["0","0"],"integration_width_s":["0.001","0.01"]}
```

The [EasyEXPERT guide, printed 4-18](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=312) relates the returned Time to the start of ADC integration. Under this optional gate the start lies at the reported timestamp plus any declared start error; it tests the entire interval from that start through the end after the declared positive integration width. The endpoints of the allowed window are inclusive. A start at 0.999 s under this example can fit for a 1 ms integration width, but not for 10 ms. A 10–20 ms width cannot fit at all. The output counts the guaranteed, possible-only and impossible rows without dropping any; only all-guaranteed passes. The per-point envelope is the full Cartesian product of the supplied bounds; possible-only does not establish a common clock/error witness across points. This extension does not measure integration width, infer absolute time, or align a separate strobe, device write, channel or capture. Do not substitute measurement interval or overhead time for integration width.

## Require separate aperture evidence for every named measurement channel

The [EasyEXPERT guide, printed 4-71](https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=365) describes retaining time data for the first-starting measurement channel. Its fast LINEAR exception starts measurements simultaneously, but does not establish identical ADC integration starts or widths. A supplied reference channel must be independently known to match the reported timestamp across the receipt; do not infer it or the sign of integration lag from source-output or measurement ordering.

Instead of the single-reference `aperture_gate`, use:

```json
"channel_aperture_gate":{"time_basis":"CAPTURE_NATIVE","window_s":["0","1.005"],
 "reference_channel":"A","reference_start_error_s":["0","0"],"required_channels":["A","B"],
 "channel_evidence":{"A":{"relative_start_s":["0","0"],"integration_width_s":["0.002","0.002"]},
                     "B":{"relative_start_s":["0.006","0.010"],"integration_width_s":["0.002","0.002"]}}}
```

The start for each channel is the reported stamp plus the declared reference error and independently bounded relative start. A shared reference error is not an independently measured channel skew. At 0.999 s the reference aperture fits but B cannot fit the full interval. Missing evidence for a required channel is not compatible (exit 1); it is not imputed, including in fast mode. Every required channel and visible row must be guaranteed under the declared envelopes. The supplied roster and bounds are not authenticated by this check. If a Classic setup is also declared, its measurement-channel count must match the required roster. Containment alone does not test inter-channel overlap, synchronized sample times, clock alignment, or a reconstructed physical integration trajectory.

When the experimental contract also requires all channel aperture envelopes to overlap, add `"minimum_common_aperture_s":"0.001"` to the channel gate (at least two required channels). The exact minimum and maximum common durations are reported as rational seconds. Equality to the positive threshold is enough; touching endpoints are a duration of zero. Every channel can fit within the allowed window yet still have zero common duration.

The overlap calculation uses the Cartesian product of the declared relative start and width bounds. Shared reference timestamp error translates every aperture equally and does not affect overlap. A possible-only outcome, impossible outcome or missing channel evidence does not pass. The guarantee applies only to the declared aperture envelopes, not simultaneous instantaneous sampling or common support within ADC averaging; no new timing is inferred from the row.
