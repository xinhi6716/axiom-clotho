# Score an entire frozen I–V roster against one gain and offset

A synthetic two-knot example separates two questions. Earlier readings fix the
offset to zero, but leave the positive gain between 1 and 2. The frozen outward
and return references are both 1 µA with zero latent current. A later read of 1
µA on the outward branch needs gain 1; a read of 2 µA on the return branch
needs gain 2. Both are individually possible. **The curve is impossible under
one fixed transfer.** Changing the second read to 1 µA makes the same roster
jointly compatible. A missing return read makes the curve **unscored**, not a miss.

## Two phases, two externally witnessed byte records

1. Before outcomes: freeze one named slot, identity and ordered roster, global
   gain/offset priors, earlier measured calibration rows and the **prespecified**
   target reference/latent bands. Future knots have no device-current field.
   The frozen artifact is the *implicit joint prediction set*; it is not a set
   of independently issued point bands or output from a fitted hardware model.
2. In a real workflow an independent registry must bind these exact frozen
   bytes, unique slot and issue time before acquisition. An independently
   qualified receipt must later bind the exact held bytes and log time; include
   the recorder's per-knot acquisition and result-availability windows. Keep
   both artifacts immutable. The program checks hashes and declared timing,
   not signatures, trusted clocks, truth of values or actual independence. Two
   different attestor labels are not proof; a genuinely independent service
   may log both records. Neither attestor may be the declared observation recorder.

Run this synthetic replay from the repo root with a native `clotho` on PATH:

```sh
D=examples/affine-curve-score
T=$(mktemp -d)
clotho freeze-iv-affine-curve --input "$D/plan.json" --out "$T/frozen"
python3 - "$D" "$T" <<'PY'
# Demonstration only; filling a hash locally is not independent attestation.
import hashlib, json, pathlib, sys
d, t = map(pathlib.Path, sys.argv[1:])
for name, field, blob in (
    ('seal', 'prediction_sha256', t / 'frozen'),
    ('receipt', 'held_sha256', d / 'held.json'),
):
    x = json.loads((d / (name + '.template.json')).read_text())
    x[field] = hashlib.sha256(blob.read_bytes()).hexdigest()
    (t / name).write_text(json.dumps(x))
PY
clotho score-iv-affine-curve --prediction "$T/frozen" --seal "$T/seal" \
  --input "$D/held.json" --receipt "$T/receipt" --out "$T/score"
cat "$T/score"
```

The example returns `joint_incompatible`, `marginal_compatible:[true,true]`,
one scored curve and two scored knots. Pointwise booleans each use *all* earlier
calibration rows and one held row. They are diagnostics, **not** two independent
trials. On a compatible curve, `joint` contains the exact gain support and
one common `gain_cf`/`offset_cf` witness. No fitted gain is exported for a
miss or HOLD. The CF encoding is `[negative, [binary integer quotients…]]`,
as for the scalar affine forecaster.

## Match contract and abstentions

- Every point key carries an ID, branch, attained voltage in volts and grid
  tick. Rationals are `[i64 numerator, positive i64 denominator]`; equal
  rational voltages match even with different denominators. IDs are distinct
  across past and targets; all grid ticks strictly increase. The ordered 2–32
  target keys must match exactly. Repeating a voltage on a return branch is
  allowed. Missing, duplicated, reordered or extra held points are **not** a
  license to pick a matching subset.
- At least three earlier rows at distinct attained calibration voltages
  (maximum 24); every row's acquisition and receipt are qualified, the fixed
  transfer and gain/offset calibration are independent of targets, and all
  bands are hard, jointly defensible bounds. The global qualification covers
  all rows; optional per-past-row/per-planned-knot `qualified:false` vetoes
  it. Each held row needs explicit qualification. Declare fixed device,
  preparation, route, terminal/measurement plane, instantaneous point
  operator, physical grid clock, external receipt clock and current unit. No
  interpolation or branch, aperture or unit conversion. The grid tick is a
  physical coordinate; only external windows are compared against external
  windows.
- Every external comparison is strict: `[a,b] < [c,d]` iff `b < c`.
  Independent calibration is ready before past acquisitions, past acquisitions
  precede their receipts and are physically ordered. All past receipts and
  target input availability precede the external issue window. All held
  acquisitions follow it, follow the registered order and precede their own
  receipts; every receipt precedes the external archive log. Equality,
  overlap, and unestablished time order do not qualify. Acquisition and
  availability are different events; delayed arrival need not match scan order.
- A chronologically ineligible case, a prior already incompatible before
  observation, or an unmatched/unqualified/incomplete held roster produces
  `hold_*`: one registered curve, zero scored curves, and **all** registered
  knots unscored. If the entire held file or its receipt never arrived, omit
  the missing option; the independently sealed registered slot still returns
  those counts. Report these abstentions, not just complete-case percentages.
  No validator for a single file can discover a never-submitted slot: the
  independent registry must enumerate every slot once for a cohort.
- Invalid syntax, wrong fingerprints, altered or noncanonical frozen bytes,
  reversed windows and malformed active bands fail before creating output.
  An issue regenerated *after* outcomes is not a substitute for the original
  exact bytes **and** a trustworthy prior seal. The SHA-256 checks alone
  neither authenticate an attestor nor prove when anyone saw the data.

## Exact joint test

For each row there must exist actual values in its closed boxes satisfying
`D = L + gR + b` at the same pair `(g,b)`, with `g>0`. At a fixed gain,
the necessary and sufficient offset bounds for row i are

```
Dlo_i − Lhi_i − g Rhi_i ≤ b ≤ Dhi_i − Llo_i − g Rlo_i .
```

Include the independently calibrated offset endpoints as constant lower and
upper lines. Require **every lower line ≤ every upper line** and intersect
the resulting linear inequalities with the calibrated gain band. A nonempty
closed interval is both necessary and sufficient: take its left endpoint for
g and the largest lower line there for b. All row-wise intervals then
intersect the corresponding closed device boxes at this same pair. This
argument uses row-wise interval freedom apart from the declared common gain
and offset. A coupled reference error, uncertain voltage, nonlinear gain,
time-varying transfer or shared latent process can require a different model.
Compatibility is existential, not complete containment of the reported band,
and not statistical coverage, a closure between knots, physical mechanism
identification, device accuracy, or evidence on a new lot.
