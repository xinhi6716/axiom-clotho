# Does one calibration explain the signed contrasts at *every* read voltage?

`clotho audit-iv-multivoltage-shared-gain --input QUALIFIED_ROWS.json --out NEW.json`

At each attained voltage, let D be the signed device contrast, R its paired
signed reference contrast, and L the latent contrast allowed by a prespecified
hypothesis. Ask whether **one** positive gain in an independently established
hard calibration band can satisfy D − gR = L for all rows. Unlike the
[single-voltage signed contrast](iv_reference_gain_contrast.md), this audit
also reports what would fit if each voltage were allowed a different gain.
It is retrospective, not a held-voltage prediction.

## Minimal synthetic counterexample

```json
{
  "schema": "clotho.iv-multivoltage-shared-gain-query.v1",
  "same_transfer_qualified": true,
  "joint_hard_boxes_qualified": true,
  "independent_gain_calibration_qualified": true,
  "latent_bands_prespecified": true,
  "matched_voltages_qualified": true,
  "calibrated_gain": [[1,1],[2,1]],
  "rows": [
    {"id":"positive", "voltage":[1,1], "device":[[1,1],[1,1]], "reference":[[1,1],[1,1]], "latent":[[0,1],[0,1]]},
    {"id":"negative", "voltage":[-1,1], "device":[[-2,1],[-2,1]], "reference":[[-1,1],[-1,1]], "latent":[[0,1],[0,1]]}
  ]
}
```

Separate fits give 1 and 2, respectively. There is no shared gain:
`status = incompatible`, `all_separate_compatible = true`.
The witnesses for the lower (> upper) and upper constraints are the negative
and positive voltage rows, respectively. Widen the first D to [1,2] and the
common set becomes the **closed singleton {2}**. Touching counts.

For fixed positive g, the attainable device-minus-reference values form
[Dlo − g·Rhi, Dhi − g·Rlo]. They intersect L exactly when

    (−Rhi)·g ≤ Lhi − Dlo       and       Rlo·g ≤ Dhi − Llo.

Intersect both affine half-lines from **every** row with the same calibration
band. Negative coefficients reverse the bound direction; zero coefficients
are tautologies or contradictions without division. No independence
assumption about error *probabilities* is involved. Exactness and the
constructed witnesses concern only the declared simultaneous Cartesian
boxes: D, R and L may take any allowed values within each row and across
rows, with g as their only additional link. Extra unmodeled dependencies
can remove witnesses, never add them.

## Reading the result

- Inputs use `[signed i64 numerator, strictly positive i64 denominator]`;
  bands contain two ordered inclusive endpoints. Supply 2–256 distinct
  attained voltages, using consistent voltage units, D/L units and R units
  with the declared gain conversion. Equivalent voltages are duplicates even
  with different denominators. Row IDs are unique 1–64 ASCII alphanumeric,
  hyphen, dot or underscore labels.
- The five qualifications concern the physical transfer, simultaneous hard
  bounds, calibration independent of the tested rows, prespecification of
  the latent constraints, and actually matched device/reference voltages and
  acquisition conditions within each row. The software does not establish
  these prerequisites by fitting these same data.
- `joint_gain_cf` is the exact common closed set or null; `marginals` reuse
  every supplied box and calibration but relax only the common-gain
  requirement. On success `witness_gain_cf` is the midpoint; each returned
  row realizes the original equality and lies in its three boxes.
- `constraint_extrema` reports the strongest lower and upper inequalities
  from nonzero coefficients and calibration; all tying row IDs and tied
  calibration bounds are retained. On exclusion, the extrema may cross
  and are **not an interval**. A zero-coefficient contradiction instead
  appears in `constant_conflict_ids`, even if the two extrema do not cross.
  Numeric results use signed continued fractions (negative flag, unsigned
  binary quotient strings).
- Missing qualification or absent numeric payload yields `hold` with no
  fit, while a malformed supplied qualified payload is rejected. Exclusion
  falsifies the joint declared model, not the reference fixture, a device
  mechanism, or the experiment by itself. There is no measured-device
  accuracy, calibration confidence level, or permission to operate hardware.
