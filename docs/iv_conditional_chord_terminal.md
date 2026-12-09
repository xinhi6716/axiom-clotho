# Preissuing one raw terminal voltage from a measured prefix

Use this current-controlled prediction only when the target's acquired
endpoint and first interior readings are on one qualified, reproducible
branch and use the same sense plane and shared fixture as the training
controls. The three known readings do **not** establish the curvature class,
matching state, or fixture stability. Independently qualify those and
the exhaustive local current interval before issuing.

The model is `V(I) = X(I) + r I + k I³`, with one fixture and one local law
`X` throughout the interval. The local derivative is absolutely continuous
with independently bounded second derivative almost everywhere; in
particular a bounded second derivative that switches value is allowed.
The raw endpoint chord cancels the linear fixture term. The known interior
prefix then restricts which shared fixture coefficients and curvature
profiles are possible. A future point must come from one of those same
profiles, not a separately chosen constant curvature. Retain the
continuous correlated fixture polygon before optimizing. Evaluating
only its vertices or fitting a second local law to the future voltage
can give incorrect bounds.

## Issue

Run `clotho predict-iv-conditional-chord-terminal --input QUERY.json --out ISSUED.json`
before acquiring the held voltage. Query schema:
`clotho.iv-conditional-chord-terminal-query.v1`. Alongside a `case_id` and
the exact `plane` identity (cohort, plane, branch and state IDs), `config`
requires:

- `anchors_iv`: two raw `[current_a, terminal_v]` pairs, strictly ordered
  by current. `prefix_iv`: one known attained interior pair in the same
  order of units. `query_current_a`: the prespecified attained-current
  target, not its unknown voltage.
- `source_side` and `training_side`: declared drawn side identifiers
  (positive sizes). They may differ only under the common fixture/setup
  qualification. Even then, the forecast is conditional on the target-side
  anchors and prefix, not a blind prediction for a completely untouched size.
- `r_prior_ohm`, `k_prior_v_per_a3`, `fixture_aperture_a`, and
  `local_curvature_v_per_a2`: independently declared, closed bounds.
  Aperture refers to actual fixture path current, including the full
  parallel current.
- `training_controls`: up to 64 matched parallel measurements on the training
  side only, with unique `id`, `copies`, `side`, `current_a` (achieved
  per-cell band), `voltage_v` (raw array-minus-single voltage band), and
  `qualified`. Do not add target-side parallel controls or held metal-short
  observations here.
- `orientation`: `current_parametrized`, `positive_local_derivative`, or
  `negative_local_derivative`. The signed options require certification
  before issuing. Explicit flags `common_setup_qualified`,
  `curvature_family_qualified`, and `panel_exhaustive_for_query` are
  attestations, not automatically inferred checks.

An issued interval describes one raw V at one attained I. Its directed
endpoint brackets are display only. Distinguish a conflicting known
prefix or missing qualification from rejection of a held read. Separate
future predictions need not share a jointly attainable curvature profile.

## Score the delayed voltage

Keep the original issued bytes. Run
`clotho score-iv-conditional-chord-terminal --prediction ISSUED.json --input HELD.json --out SCORE.json`.
The held schema is `clotho.iv-conditional-chord-terminal-observed.v1`:
the same case and measurement identity, the lowercase SHA-256 of the
untouched issued bytes, a `qualified` flag, and
`observation: {current_a, voltage_v: [low, high]}`. The attained current
must exactly match the preissued target. The voltage interval is a closed
hard bound, not a standard error. The scorer replays the exact prediction;
a band merely touching the exact endpoint intersects, and a nearby rounded
current or voltage is not substituted. Neither the file hash nor replay
certifies acquisition chronology. Independently held parallel/metal-short
standards are separate experimental checks, not issued voltage labels.
