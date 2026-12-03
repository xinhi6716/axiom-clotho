# Offline verification of EasyEXPERT export bytes

Run the separate payload check from the repository root on a Linux staging
computer. Copy the native and CSV exports into a flat staging directory and
keep the [reconciled receipt manifest](EASYEXPERT_TAGGED_EXPORT.md) separately:

```sh
python tools/verify_local_export_payloads.py receipts.json /path/to/staged-payloads
```

The tool first validates the receipts using the same reconciliation rules as
`tools/audit_local_export_receipts.py`, then streams the SHA-256 of each declared
file by its exact basename. It rejects symbolic links and non-regular payloads,
and reports missing files, changed reads, read errors and checksum mismatches
individually. Exit 0 requires a complete receipt ledger and at least one declared
payload, all verified. Exit 1 means an incomplete ledger or payload check; exit
2 means a malformed manifest or unavailable verification environment.

If the expected result roster was frozen before acquisition, pass its
independently stored canonical plan digest to this command as well as to the
receipt-only check:

```sh
python tools/verify_local_export_payloads.py receipts.json /path/to/staged-payloads \
  --expected-result-plan-sha256 "$EXPECTED_RESULT_PLAN_SHA256"
```

A missing explicit roster, malformed digest, or digest mismatch exits 2 before
opening the payload directory, even when all files match a rewritten manifest.
The report includes `result_plan_sha256` and `result_plan_hash_compared` when
an explicit roster is present. With no supplied digest, a reported plan hash
does not establish that the roster was independently frozen. Do not derive the
expected digest from the manifest being verified.

If you separately retained the final receipt manifest's exact byte digest at
export, supply it with `--expected-manifest-sha256` (independent of the
pre-acquisition roster pin):

```sh
python tools/verify_local_export_payloads.py receipts.json /path/to/staged-payloads \
  --expected-result-plan-sha256 "$EXPECTED_RESULT_PLAN_SHA256" \
  --expected-manifest-sha256 "$EXPECTED_MANIFEST_SHA256"
```

The manifest check compares the bytes that will actually be parsed, including a
BOM, line endings and whitespace; mismatch or malformed digest exits 2 before
JSON parsing or opening the payload directory. A successful comparison reports
`receipt_manifest_sha256` and `receipt_manifest_hash_compared`. A plan pin
protects the pre-acquisition roster, not the later export checksums. The final
receipt pin can detect separately edited payload/checksum pairs even when the
plan pin still matches. It is not a signature; retain the expected digest in
an independent trusted record and do not derive it from the copy being checked.

By default this checks only declared files. For a dedicated staging directory
that must contain exactly the receipt's payloads, add `--strict-inventory`:

```sh
python tools/verify_local_export_payloads.py receipts.json /path/to/staged-payloads --strict-inventory
```

The opt-in check reports missing exact basenames, undeclared entries (including
hidden names), casefold aliases of observed or expected names, non-regular
entries and entry stat errors. It checks a flat directory only: do not put the
manifest, notes, subdirectories, links, or other runs in that directory. It
does not descend into or read undeclared entries. Success also requires no
observed directory metadata change from before the census through hashing
and a final metadata recheck of each hashed name. The final pass can catch an
earlier file edited in place while a later one was hashing, even when directory
metadata is unchanged. A file with matching bytes when read can therefore
still make the strict check fail via `changed_after_hashing` or
`unreadable_after_hashing`. Before accepting that check, the verifier also
compares the original folder path with the opened directory object. If an
ancestor is moved and the same path now identifies another folder, the bytes
read from the original descriptor may all be correct, yet the strict result
fails as `selected_path_rebound`. A final path lookup error also prevents
acceptance; it is reported separately as `selected_path_stat_error`. This is an
observed end-of-check comparison, not a guarantee about later path resolution.
An inventory over 4,096 entries is unavailable (exit 2), never a partial pass.
This is not an atomic snapshot, portable filesystem collision model, or
substitute for a quiescent directory.

If every declared payload must be a separate staged file, add `--distinct-files`:

```sh
python tools/verify_local_export_payloads.py receipts.json /path/to/staged-payloads --strict-inventory --distinct-files
```

This additional check compares device and inode identities of the files actually
opened and hashed. It rejects different declared names referring to the same
filesystem object (for example, a native export hard-linked to its CSV name)
and reports names whose identities could not be established. It works without
the whole-directory census and does not inspect links outside the declared
file set. Identical bytes in separately staged files are still allowed. Separate
objects establish neither distinct export actions nor distinct measurements.
Use a quiescent staging directory and compare against a trusted receipt manifest
recorded at export. Matching bytes do not authenticate the receipt, establish
that a native/CSV pair came from the same physical run, or validate timestamps,
measurements, or either file format. No instrument connection is used.

For an operator-imposed cap on verification of a large or sparse stage, add
`--max-hash-bytes N`. The checker reserves each regular file's observed
descriptor size against the shared budget before hashing, in manifest order.
A nonfitting file is marked `not_hashed_byte_budget` without an actual digest;
verification continues with later files that fit. A reservation is not refunded
after a mismatch or read interruption, and a skip makes verification incomplete
(exit 1). For example, for export sizes 70 and 40 bytes and cap 100, only the
first is hashed; for cap 40, only the second is hashed. The report lists the
cap, reserved bytes, and skip count. This bounds payload bytes admitted to
SHA-256, not metadata I/O, filesystem read-ahead, the end-of-file probe, or the
standalone manifest read. Without the option there is no new payload-size cap.

### Require byte-distinct exports of the same kind

Use `--distinct-content` when separate results in your collection protocol
should have different native exports and different CSV exports. Two independent
files can be copies, so `--distinct-files` alone cannot enforce this check.
The report groups equal verified SHA-256 digests only within the same export
kind and reports unverified names separately. A duplicate group or unverified
name makes this optional gate fail with exit 1; default verification is unchanged.

Legitimate exports can be byte-identical, so enable this only where the protocol
requires distinct bytes. Byte-distinct exports do not prove independent
acquisition: headers, formatting, or other byte-level changes can differ even
for the same recorded signal. This option does not compare decoded traces.

### Minimum verified payload size

A hash match alone can accept an empty placeholder if the receipt records the
SHA-256 of an empty file. When the export contract independently specifies a
minimum size, use `--minimum-native-bytes N`, `--minimum-csv-bytes N`, or
both. A floor of 1 refuses empty exports; the floor is inclusive. The report
distinguishes verified payloads below the floor from payloads whose bytes
were not verified, and either is a non-pass for the selected kind (exit 1).
The options do not alter the default byte-verification behavior and do not
certify a file's format, record count, or acquisition validity.
