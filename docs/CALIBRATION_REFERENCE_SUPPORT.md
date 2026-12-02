# Bounded-fault scalar reference support

Run the independent audit before interpreting model assessment on a common
scalar calibration correction. Save the expected hash, physical offset range,
and maximum invalid certificate count before examining held outcomes.

```bash
python tools/audit_calibration_reference_support.py \
    --references references.csv --references-sha256 "$FROZEN_SHA256" \
    --offset-low -2 --offset-high 2 --max-invalid 1
```

The reference CSV must contain unique nonblank IDs and closed finite bounds:

```csv
reference,offset_lower,offset_upper
left,-2,-1
wide,-2,2
right,1,2
```

For R certificates the support retains offsets inside the hard offset range
and satisfying at least R−k certificates. It is the exact union of all
R−k certificate intersections clipped to the declared range; a sorted
endpoint sweep computes it in O(R log R) time and O(R) memory. The output
preserves singletons and disjoint pieces instead of filling gaps. In the
example it gives `[["-2", "-1"], ["1", "2"]]`, not `[["-2", "2"]]`.
A successful report with status `EMPTY_REFERENCE_SUPPORT` means the reference
evidence, declared range, and fault budget are mutually inconsistent.
Malformed inputs or a hash mismatch exit 2 with no result.

This is a deterministic assumption about fault domains, not a statistical
confidence level. Different IDs alone do not make the bounds independent:
several measurements on the same apparatus may share a failure mode. Use
traceable, separately justified certificates and an externally defensible
fault budget; do not tune the budget from held-out losses. A probabilistic
uncertainty interval cannot be substituted for a hard bound without changing
the guarantee. The tool does not establish reference correctness, infer
unseen-device coverage, or inspect any model outcomes.

To audit a particular proposed correction, add `--probe-offset DECIMAL`.
The optional JSON probe separates hard-domain membership from the number
of failed certificates or physical failure units. It reports the sorted
failed IDs, their count and the resulting admissibility. A contradictory
failure unit appears once at every probe. Failure at a proposed offset
does not itself identify a malfunctioning reference. No probe changes the
budget, its evidence, or the reported support.

If an externally justified implementation tolerance applies, add
`--perturbation-radius DECIMAL` to report the centers for which every
offset in the closed symmetric neighborhood remains inside the frozen
support. For each component `[a,b]` and radius `r`, this emits
`[a+r,b-r]` only if `b-a >= 2r`. It includes exact-fit singletons,
respects the hard range, never fills a hole, and does not require the
same certificates to pass at every offset. The underlying support and
its status do not change. With `--probe-offset`, the report shows
whether the whole neighborhood fits as well as whether the point alone
is admissible. This checks the stated deterministic budget, not the
probability of calibration drift.

### Mandatory reference anchors within the existing budget

Use repeatable `--require-valid ID` when the design prespecifies some frozen
references that must agree. In grouped mode name the **failure unit**, not a
member reference; every certificate associated with that unit must agree.
A nominated unit still participates in the original fault budget. Its
intersection with the existing support is required as an additional constraint;
disconnected pieces stay distinct, and incompatible nominations can leave empty
support even with a permissive budget. Unknown or repeated nominations are input
errors. The report includes sorted `required_valid_ids` and, for an optional
probe, `failed_required_ids`. A within-budget probe can still be inadmissible
when it fails a mandatory anchor. Any requested perturbation neighborhood is
computed on the constrained support. Without this option the report is unchanged.

The command does not establish that an anchor is physically privileged or
justify selecting one after seeing which offset/model it favors.
