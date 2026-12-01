# Empirical coverage of complete attempted I–V paths

`tools/audit_rram_path_coverage.py` scores saved intervals, not a model.
Unlike [saved group interval scoring](SAVED_INTERVAL_EVALUATION.md), it
denominates over an external pre-outcome attempted roster even when the
prediction producer drops an entire device, branch, or row. It emits only
aggregate counts and two input digests.

Freeze and independently record the SHA-256 of the exact roster JSON bytes
before outcomes are collected or inspected; use that same digest for every
arm. Example roster:

```json
{"schema_version":1,"attempted":[
  {"device":"D1","branch":"out","step":0,"voltage_v":"0.10"},
  {"device":"D1","branch":"back","step":0,"voltage_v":"0.10"}
]}
```

A result document has fields `schema_version` (1), `roster_sha256` (the
same lowercase digest), and `results` (zero or more rows). Each row has the
four roster fields plus `observed_a`, `lower_a`, `upper_a`, where missing
means null. A missing interval requires **both** endpoints null. The
three measurement fields use SI amperes. Voltages and currents are exact
plain decimal strings (up to 24 digits on each side, no exponents).
Closed intervals count endpoints; inverted intervals fail. Coordinates
join by exact `(device, branch, step)`; repeated voltage at different steps
or branches remains different attempted queries. Voltage equality is exact
numerical equality, e.g. `0.10` equals `+0.1`. Duplicates or extras fail.
The roster, not this tool, defines which paths and steps were attempted.

```sh
python tools/audit_rram_path_coverage.py attempted.json arm.json \
  --expected-roster-sha256 "$INDEPENDENTLY_RECORDED_ROSTER_SHA256"
```

A device is **all covered** if all attempted queries on all branches are
present and covered. A device with any observed miss is a **known miss**
even if other queries are missing. All other incomplete devices are
**indeterminate**. The all-covered count over all attempted devices
is a lower empirical bound, and adding indeterminate devices gives an
upper bound; these are **not confidence intervals or future guarantees**.
The result also separates absent result rows from absent observations,
intervals, or both. Denominator is never the intersection of available
arms or the subset of devices that returned results. Voltage support,
physical device identity, units, prior freeze timing and held-out split
provenance require independent receipts. Exit 0 means a valid receipt,
not scientific success; malformed files fail with exit 2.
