# Score paired schedule-mode I–V forecasts on new physical owners

Keep the original issuance inputs and exact `issued.json` bytes. Before the first acquisition, independently publish the digest of the issue. The independent receipt must bind those bytes, not a rounded curve, a timestamp from the later labels, or a hash someone computed only after seeing the sweep.

```sh
clotho score-iv-ridge-paired-mode-band --artifact model.json --plan plan.json \
  --calibration calibration.json --cal-issued cal-result.json \
  --cal-query calibration-inputs.json --input future-inputs.json \
  --issue issued.json --seal seal.json --held achieved.json --out scores.json
```

* The seal schema is `clotho.iv-paired-ridge-seal.v1`: `issue_sha256, recorded_tick, independent_pre_acquisition_publication_qualified`. The CLI checks exact model replay and requires `issue_tick <= recorded_tick < first sweep` for the scored owner. A locally supplied receipt does not establish real independent publication; that is an acquisition-system responsibility.
* The held schema is `clotho.iv-paired-ridge-held.v1`: `issue_sha256, grid, actual_paired_owner_order_and_fixture_qualified, rows`. Each row identifies `owner, mode, actual_sweep_start_tick, released_tick, repeats: [{id,tick,curve_a}]`. Join repeats by their registered ID; their order in the JSON does not matter, but their measured times must match the registered order. Keep the actual signed waveform. Acquisition times must be strictly increasing and one mode's last repeat must precede the next mode's start. A missing curve is null, not zero. Unknown owners, duplicate cells and replacement repeat identities are errors.
* For an arm's whole-owner score, **every** registered mode, repeat and signed knot must be present and inside its inclusive band. The report separates registered, fully observed, computed issuance, independently sealed issuance, scored and covered denominators. A late seal can still leave a fully observed acquisition, but none of its covered outcomes are scored. It also pairs the joint and comparator outcomes on exactly the same scored owners. Per-mode diagnostics can score a supplied mode of a partially observed owner; those cells are never promoted to a joint success or counted as a different device. Simultaneous observed coverage here is not a causal intervention guarantee.
* Synthetic regression: three registered devices; one lies exactly on the joint boundary, one lacks its second mode, and a third exceeds the radius only at one knot of its last repeat. The denominator is three registered, two scored and one covered, even though the first mode alone covers three of three. At nine calibration owners and 90% target the Bonferroni arm with two modes has no finite radius. Run `cargo test --locked -p clotho-cli --test iv_paired_mode_joint_scoring` from `rust/`.
