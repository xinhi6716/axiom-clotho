# Plot a tagged EasyEXPERT I–V export offline

Start with the single tagged **By Row Text File Export** described in
[the tagged export guide](EASYEXPERT_TAGGED_EXPORT.md). Enable data names and
units and select double quotes. Keep your original export unchanged.

```sh
python tools/normalize_easyexpert_iv.py sweep.txt sweep-plot.csv \
  --delimiter tab --voltage Vmeas --current Iread --status Quality
```

Replace the example labels with exact names from the export's `Data Name` row
and verify the channel setup independently. The converter neither chooses nor
distinguishes a measured voltage channel from a commanded voltage channel.
Select comma instead of tab when appropriate. Omit `--status` when no known
point-status column was exported. Its values are passed through unmodified
when explicitly selected; absent or blank status does not establish that the
measurement is valid.

The selected columns must declare supported voltage/current units in the
`Data Unit` row; blank, unknown and incompatible units fail rather than guessing.
If both selected columns declare Dimension1, the two sizes must match; a
scalar cannot be paired automatically with a longer sweep. A declared
Dimension1 of either selected I/V channel also cannot exceed the number of
actual `Data Value` rows. A record can contain a blank selected field, but
absent records fail rather than silently shorten the sweep or create
synthetic tail rows. The raw tagged reader can still inspect the available
records. If both selected sizes are equal and shorter than the block, only
those selected rows are emitted; trailing auxiliary-only records remain in
the raw audit. If exactly one selected size is unknown and the block has rows
beyond the declared size, conversion rejects the ambiguous extent rather
than trimming a potentially longer selected channel or adding phantom points.
Missing sizes are not inferred. Output matches the [plain I–V workbench CSV](IV_CSV_WORKBENCH.md), including
zero-based acquisition `index`, `voltage_V`, `current_A`, and optional
`status_raw`. It retains original sample order, repeated setpoints, and blank
selected cells; blanks are never rewritten as zeros. The index enumerates the selected
`Data Value` rows, not physical source lines or device IDs. Use the tagged
reader separately to inspect source line positions. Invalid or ambiguous
tagged exports fail, and existing output files are never overwritten. The final
name is published only after a complete write, on a filesystem supporting hard
links.

For source lineage, record the raw acquisition artifact's SHA-256 when it is
frozen and then pass `--source-sha256 <64 hex digits>` to the tagged auditor or
either I–V normalizer. This verifies the complete bytes, including BOM, line
endings, and unused records; even a semantically equivalent re-export may have a
different hash. Each command parses a private snapshot of the same bytes it
hashed, not a second read from the source path. A mismatch produces no audit
JSON or normalized CSV. File identity does not verify instrument provenance,
acquisition ordering, or how the expected digest was obtained.

Add `--source-line-end` to append the one-based physical ending line of
each selected `Data Value` record in the original tagged file. Preambles,
blank lines, and quoted multiline fields affect this location; the
zero-based measurement index is unchanged. Auxiliary-only trailing rows
remain outside the selected trace. Combine this option with
`--source-sha256` to pin the exact source bytes you use to look up a record.

If neither selected channel declares Dimension1, a trailing record that
contains only other channel values does not prove an I/V slot exists at
that index. Conversion rejects this ambiguous extent even when the auxiliary
channel is not selected as status. Blank I/V records before a later populated
I/V row, or wholly blank trailing records with no auxiliary-only tail, still
retain their original index. Export both selected dimensions to distinguish
an actual trailing I/V blank from auxiliary padding; the archive reader
remains available for the unprojected records.

Select a regular input file (a symlink to a regular file is allowed).
Named pipes, directories and device nodes are not supported: the converter
needs stable, seekable input for encoding detection and optional raw-byte
verification. Save streaming instrument output to a file first.

### Preserve an explicitly selected pointwise time vector

Add `--time-channel NAME` using the exact `Data Name` in the same tagged
block. The vector must declare a `Dimension1` equal to the selected I/V
row count and a `Data Unit` of `s`, `ms`, `us`, `µs`, `μs` or `ns`.
The appended fields are `time_raw` (original field), `time_unit`
(original declaration) and `time_s` (normalized to seconds). Blank fields,
repeated readings and resets stay in source order. Missing time is not
inferred from filenames, preamble dates, row numbers or voltage steps.
The projection does not certify the clock origin or continuity. Without
the option the existing output columns are unchanged.

For analyses that require measured I/V at every planned point, use
`--require-complete-iv` with `--require-declared-extent` on the tagged
normalizer. This checks both selected measured channels in every selected
record. A valid status token does not stand in for an absent value, while
a numeric zero counts as observed. Unrelated channel tails stay excluded.
Missing values prevent CSV publication rather than being interpolated or
dropped. This does not establish read timing, accuracy or absence of
compliance; the default path still preserves missing values for audits
that require their original masks.
