# Audit paired sampled I–V switching brackets

Run `python tools/audit_iv_switching_brackets.py synthetic-or-approved.json`.
Provide an object with `schema: "iv-switching-brackets-v1"`, `threshold` as
an exact decimal string in the current unit, and `trigger` equal to
`"at_or_above"` or `"at_or_below"`. In the `trajectories` array give every
planned branch a unique caller-defined `trajectory` key, its ordered strictly
monotonic `voltage` grid, and three equal-length current arrays named
`observed`, `baseline`, and `candidate`. Include missing samples as JSON
null, not dropped points, and encode all other numbers as decimal strings.

The first sampled threshold hit is inclusive. An initial hit is left-censored;
after a completely observed nontriggering prefix it produces the adjacent
voltage bracket in acquisition order, which is not sorted on descending
branches. A missing point before a possible first hit makes it indeterminate;
a missing point *after* a bracket does not undo the bracket. An entirely
observed nontriggering branch is `no_sampled_crossing`, not proof that the
physical trace never crossed between samples. No interpolation, simulator,
fit, or continuous threshold estimate is used.

The JSON receipt preserves all attempts, the three per-status counts, and the
number jointly bracketed. A high conditional accuracy on the jointly bracketed
subset is not full observed coverage. Before outcome access, specify which
physical branch, current unit, trigger and threshold define each endpoint;
this tool uses caller declarations, not authenticated timestamps, device
identities or physical mechanism. SET and RESET definitions can require
separate invocations. Current arrays are not printed, but trajectory
identifiers and event bracket voltages are, so review output before sharing.
