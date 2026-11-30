# Audit saved replay values by their declared role

Run `python -m groupbench.phase_integrity plan.json values.json` with the
installed package. This opt-in, local diagnostic does not fit or score a model,
drop rows, change values, infer units, or certify that any value was available
at prediction time.

The separately prepared plan defines the complete roster and one common
numeric domain for this stage. For example, with a positive resistance
convention, a negative value in initial history or in a revealed feedback row
fails even when every score value is valid:

```json
{"schema_version":1,"value_domain":"positive","rows":[
  {"row_id":"in","role":"initialization"},
  {"row_id":"revealed","role":"feedback"},
  {"row_id":"held","role":"score"},
  {"row_id":"reserved","role":"unused"}
]}
```

```json
{"schema_version":1,"rows":[
  {"row_id":"in","value":10},
  {"row_id":"revealed","value":-1},
  {"row_id":"held","value":12},
  {"row_id":"reserved","value":null}
]}
```

The example exits 1: the model-input check fails and the score-value check
passes. The score denominator remains one, and no score is computed. Use
`finite` for declared signed data or `nonnegative` when exact zero is
admissible. JSON numeric tokens are checked by their exact sign. Each
`unused` row must still be represented, but its value is not classified.
Represent missing data with an explicit `null`; omission, an extra row, a
duplicate key or identity, or a malformed plan is rejected with exit 2 and no
JSON output. A structurally valid passing audit exits 0 and returns counts.
The output has neither row identifiers nor raw values.

Prepare a separate audit for each replay stage or differently defined
quantity, and assign roles before inspecting the values. This check does not
prove the plan was frozen, that the replay actually followed it, or that the
declared physical convention is the right one for the source.
