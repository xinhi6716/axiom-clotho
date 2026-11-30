# Audit bipolar sweep geometry against a capture plan

Run the outcome-free geometry check with a separately frozen list containing
one `trace_id` per planned capture, one column only:

```sh
python tools/preflight_rram_bipolar_sweeps.py geometry.csv --expected-trace-roster planned.csv
```

Use the identifiers from the original acquisition plan, not a list regenerated
from the surviving geometry. The plan counts even a completely absent capture;
a geometry file with only a valid header then reports every planned trace
missing. The statuses distinguish missing, observed but unrecognized, and
recognized planned traces. Unexpected traces are counted separately and cannot
replace missing ones. Only aggregate counts are printed.

With the roster, exit 0 means all and only expected traces have recognized
geometry in the selected global or four-local-clock mode; exit 1 reports
coverage/geometry mismatch; exit 2 means malformed input. A recognized bracket
does not become a measured center voltage. Other optional diagnostics retain
their existing informational scope. Without the roster, existing outputs and
exit behavior are unchanged. The roster does not authenticate the plan, verify
physical lineage, or certify measurement timing or device eligibility.
