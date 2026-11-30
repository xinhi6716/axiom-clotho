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

### Compare branch durations at common voltage landmarks

`--local-return-duration-ratio-band MIN MAX` compares the return elapsed
duration divided by the outbound elapsed duration, within the same trace
and polarity. It requires `--confirmed-four-local-segment-clocks`. All
bounds are exact fixed-point decimals; the closed band can include a
single ratio (for example `1 1` for exact equality).

At each polarity the four-leg geometry supplies shared zero and apex
endpoints. Consecutive common voltages also use any exact shared interior
landmarks. Spans consisting of single observed steps in both legs are
reported separately from spans with unmatched interior rows on either
leg. Timing is elapsed between the two vertices in each leg, regardless
of scan direction; no subtraction crosses a clock reset. Equal grid
shapes alone do not imply equal branch timing. For example, identical
outbound and return landmarks across `0 to 1 V` traversed in one and two
local ticks respectively produce ratio `2`.

The ratio is a comparison in the declared clock units, not evidence of
comparable physical clocks, matching instantaneous slew, dwell or
settling during a span, device dynamics, or measured hysteresis. In
particular, an unmatched interior row is not interpolated. The receipt is
diagnostic only and exposes no per-trace identifiers or raw values.
