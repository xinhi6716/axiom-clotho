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

This checks only declared files, not an inventory of unlisted directory entries.
Use a quiescent staging directory and compare against a trusted receipt manifest
recorded at export. Matching bytes do not authenticate the receipt, establish
that a native/CSV pair came from the same physical run, or validate timestamps,
measurements, or either file format. No instrument connection is used.
