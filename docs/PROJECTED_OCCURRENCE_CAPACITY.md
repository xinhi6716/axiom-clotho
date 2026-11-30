# Exact support for declared endpoint projections

A released endpoint table can reorder rows and omit intermediate coordinates.
Literal full-row equality can then miss matches, while matching each endpoint
independently can reuse one donor to explain two released occurrences.

Supply the independently declared scope, projection, types, and units in a
bounded JSON document (at most 20,000 rows per roster and 32 columns). Each row is `[scope, coordinates]`; each row occurrence
is distinct, even when its coordinates are repeated. Column indexes are
zero-based; the ordered index list maps each derived column to a distinct source
column. Source and derived types and units must agree at every mapped index.
Supported kinds are `text`, `integer` (signed 64-bit JSON integers, not booleans),
and `decimal` (strings, with exact decimal equality and no binary64 roundtrip).
Use a consistent unit label such as `dimensionless` for unitless coordinates.
Scope and text are exact, case-sensitive labels. Unresolved scopes `unknown`,
`unreported`, and `not_reported` are rejected case-insensitively.

This fully synthetic manifest selects two endpoints and ignores the middle
coordinate:

```json
{
  "schema_version": 1,
  "source_columns": [["integer", "tick"], ["decimal", "mA"], ["decimal", "mA"]],
  "derived_columns": [["integer", "tick"], ["decimal", "mA"]],
  "source_indices_for_derived": [0, 2],
  "source_rows": [
    ["chip-A/cell-1", [0, "2", "5"]],
    ["chip-A/cell-1", [0, "3", "5"]],
    ["chip-A/cell-1", [0, "15", "2"]]
  ],
  "derived_rows": [
    ["chip-A/cell-1", [0, "2"]],
    ["chip-A/cell-1", [0, "5.0"]]
  ]
}
```

```sh
python -m groupbench.projected_occurrence_capacity manifest.json
```

The receipt reports two matchable derived occurrences, zero unmatchable, and
an ambiguous complete assignment. If the two derived rows both require the
endpoint 2 above, only one is matchable. Cross-scope rows cannot supply a
missing donor. For each exact signature with source capacity `n` and derived
demand `d`, maximum support is `min(n,d)`. A full assignment is
impossible if `d > n` for any class. Otherwise, each demanded class has
`n!/(n-d)!` labeled assignments, and independent classes multiply. The
receipt reports 0, 1, or at least 2, without enumerating permutations. An
empty derived roster has one vacuous assignment.

The receipt returns counts only. It does not infer scopes, conversions,
projection metadata, physical identities, or source ancestry. A compatible
or unique assignment does not prove actual lineage or independence; duplicated
source rows at intake will still be counted as separate occurrences. Use an
independently frozen, complete roster, not a value-derived scope or an
outcome-tuned projection.
