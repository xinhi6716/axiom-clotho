# Declared RRAM waveform alias split preflight

`tools/preflight_rram_group_split.py --waveform-fingerprints fingerprints.csv`
adds a metadata-only preflight to the fit/evaluation and optional calibration
split audit. Supply a complete CSV with exactly
`chip,address,lane,episode,waveform_sha256` in that order. It must contain one
lowercase SHA-256 declaration per unique episode in the combined role rosters,
with no extras or duplicates. All role and fingerprint inputs must be separate
regular files.

Before deciding roles or seeing results, an authorized intake process should
freeze one comparable complete waveform payload representation and its
fingerprint per episode (same fields, units, ordering and serialization). Do not
hash episode IDs, file names, or other identity labels into the payload: that
would hide exact payload copies under different names. Do not substitute a hash
of the stimulus alone for a complete waveform fingerprint. The preflight only
opens roster CSVs; it does not open measurement files, recompute payload hashes,
or infer the physical identity of a waveform.

Groups at the selected `--disjoint-at` depth are linked by common declared
digests, transitively. For example, if one fit episode matches a calibration
episode and the same calibration cell's other episode matches an evaluation
episode, the fit and evaluation cells belong to the same component even
without a digest shared directly between those two roles. No count changes when
the input rows are reordered. Count-only reports distinguish direct digest
overlap, shared components and right-role rows in those components. The command
returns 1 on any cross-role component and 2 on malformed or incomplete
receipts; it does not reassign rows. A pass excludes only the declared group and
exact digest overlaps, not near-duplicates, transformed copies, or errors in
genealogy or fingerprint generation.
