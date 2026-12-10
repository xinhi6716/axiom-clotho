# Fixed-waveform current masks from a recorded sweep

Does a second signed current already recorded on the return branch help predict a later current more than an equally costly earlier observation? This extractor gives each fixed arm only its selected earlier currents. It never interpolates, treats a scheduled voltage as an acquired voltage, or changes the physical waveform.

Freeze a plan before examining the evaluation outcomes: a versioned source identity, waveform and regime, closed attained-voltage corridor (V) for **every** acquisition ordinal, issued/target ordinals, a complete trace roster partitioned by physical owner, and two or more equal-size, distinct fixed current masks. Declare current in A. Ordinals start at 1. Selected and target corridors must be sign-definite; intervening points may pass through zero. The same voltage on two different branches is disambiguated by ordinal. All masks share the same issue time, metadata and per-current price. This is not an equal-cost comparison if actual read prices differ. The source, canonical owner identity, phase boundaries, corridor qualification, and use of only previously recorded nonintervening reads are caller responsibilities.

Keep two separate files **per split**. Each has exactly this header in this order:

```csv
source_id,waveform_id,regime_id,owner_id,trace_id,ordinal,attained_v,current_a
```

The prefix contains only ordinals 1 through the registered issue ordinal. The separate suffix contains only subsequent ordinals. Within each trace preserve acquisition order; different traces can interleave. A blank cell means unobserved, not zero. Unknown identities, extra columns, wrong phase, cross-split rows, repeated or backward ordinals, and invalid selected numbers are refused. Unselected current fields are not parsed as numbers; the table must still be valid UTF-8 CSV. Full voltage monitoring is shared qualification metadata, not extra model features. No voltage or current is reconstructed across a gap.

Use the [synthetic plan](../examples/iv-fixed-waveform-replay/synthetic-plan.json) for these example commands:

```sh
clotho extract-iv-fixed-prefix --plan synthetic-plan.json --split held --arm outward --csv held-prefix.csv --out outward.csv
clotho extract-iv-fixed-prefix --plan synthetic-plan.json --split held --arm return --csv held-prefix.csv --out return.csv
# Only after recording predictions, open the post-issue evaluation file:
clotho extract-iv-fixed-targets --plan synthetic-plan.json --split held --csv held-suffix.csv --out targets.csv
```

For example, with acquired currents `[-2,1,4,3]` at the first four qualifying points for D03-a, the outward row carries `read_1_a=-2,read_2_a=1`; the return row carries `read_2_a=1,read_4_a=3`. If D03-b has no registered prefix in the file, it **still has a row**, with `missing_ordinal` and no feature values. The label is the actual signed current at ordinal 6, not a peak, a fitted crossing, or a value inferred from ordinal 1 at the same nominal −1 V.

**Train and compare.** Extract train prefix and train suffix separately. Join only by `(plan_sha256,owner_id,trace_id,split)` and use the registered read columns, never ID/partition/status, as model features. Train on `issued` + `observed` train rows only; for example `clotho fit --csv train-joined.csv --target target_a --features read_1_a,read_2_a --model ridge --alpha 1 --ridge-inference true --out ridge.json`. After freezing selection and coefficients, an issued-only held prefix CSV works directly with `clotho predict --csv held-issued.csv --artifact ridge.json --ridge-inference true --out predictions.csv` without training rows, targets or refitting. Map its zero-based output indices back to exactly the supplied issued rows. Do not send the target CSV to prediction.

**Denominators.** The prefix lists every offered trace in the requested split. `missing_ordinal`, `voltage_unqualified`, or `missing_read` withholds the *whole* feature vector. The target output is shared by all masks; `target_status` checks only the suffix **through the target**. A later deviation or truncation changes `full_suffix_status`, not the already observed target or any issued prefix. Report each arm's offered/issued/scorable counts and the common scorable rows, with owner-macro error; when the scientific question requires complete waveforms, additionally report the number passing both prefix and full-suffix qualification rather than retrospectively deleting issued opportunities. Hold every repeat of a physical owner together. Matching plan hashes bind registration bytes, not source authenticity, sealing time or authorization. Ordinals establish acquisition order, not live result arrival. If the archive lacks receipt times, report this only as retrospective information masking, never as a pulse skipped, time saved, or proof of nondisturbance. No instrument action, causal effect, new-device validation, or performance advantage follows from extraction.
