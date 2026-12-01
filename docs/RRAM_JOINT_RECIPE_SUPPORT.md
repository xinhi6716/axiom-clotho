# Exact joint process-recipe support

Use this sidecar **before** comparing a specialist and a baseline. A device at
a combination missing from the fit recipe roster is not an exact repeat just
because every setting appeared separately. Conversely, an unseen device can
legitimately use a jointly supported, previously observed recipe. This tool
distinguishes those two claims without reading response values.

```sh
python tools/preflight_rram_recipe_support.py \
  --fit-roster fit.csv --evaluation-roster evaluation.csv \
  --axes power_W anneal_C --minimum-fit-units 2
```

Both CSVs must have the identical ordered header `unit,power_W,anneal_C`
for this invocation. Use 2–12 explicit axes. Each row declares one distinct
unit (e.g., a physical device with one fabrication recipe). The evaluation
CSV is the full attempted unit roster; it must not be filtered by whether
either model predicted or the lab measured that unit. Do not mix roles;
calibration rows do not contribute support unless independently allowed as
training inputs by the experiment and actually placed under the fit role.
Independently audit physical lineage, alias closure, lots and recipe units
with the appropriate split rules. Distinct text keys do not verify genealogy.
Collapse repeated reads or cycle exports to one unit outside this tool, under
predeclared rules.

Axes and labels are bounded ASCII tokens. They represent exact **declared**
values: freeze units, quantization and categorical encoding upstream and
apply them identically to both manifests. `100` and `100.0` are not merged;
there is no inferred rounding, nearest recipe or convex-hull claim. Invalid,
missing, explicitly unresolved, duplicated or overlap identities are errors;
unexpected fields are rejected, including response columns not in the
declared schema. Only freeze axes that are legitimate recipe inputs, not
outcomes relabeled as inputs.

Suppose fit contains two devices each at `(40,100)` and `(60,200)`. With
minimum fit units 2, evaluation `(40,100)` is `joint_supported`; a device at
`(40,200)` is `marginal_only` (both one-axis counts pass but the tuple is
unseen); `(40,300)` is `marginal_unsupported`. A seen tuple with only one fit
unit may also be `marginal_only`: the count histogram distinguishes singleton
support from zero support. Both unit and distinct-recipe denominators are
retained, and a unit can contribute to several per-axis below-floor counts.
A matching tuple does not imply density, causal identification, feasible
manufacturing, or predictive validity.

The receipt emits counts and SHA-256 of the exact roster bytes, not unit or
recipe-value labels, and writes only to stdout. Digest reproducibility is
not authentication. Keep this sidecar as a support diagnostic, not a rule
for deleting hard cases. Assess outside-support units as a separately
predeclared stratum. By default a valid receipt exits 0 even for an all-unseen
recipe holdout. Add `--require-joint-support` for a known-recipe eligibility
gate; an incomplete support receipt still prints but exits 1. Invalid
manifests exit 2 and do not emit a receipt.
