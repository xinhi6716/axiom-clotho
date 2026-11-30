# Check frozen panel condition labels before opening outcomes

Run the metadata-only check on a single independently frozen contrast. Declare
its complete panel list, distinct condition labels, and required metadata
channels. Each panel must map to exactly one condition, and each condition
must be used once. Do not apply this manifest format to repeated conditions
or to an incomplete condition ontology.

```sh
python tools/check_panel_label_consistency.py panel_metadata.json
```

Example (invented labels):

```json
{
  "schema_version": 1,
  "panels": ["panel-A", "panel-B"],
  "conditions": ["dry", "humid"],
  "required_channels": ["caption", "repository"],
  "declarations": [
    {"panel": "panel-A", "channel": "caption", "condition": "dry"},
    {"panel": "panel-A", "channel": "repository", "condition": "humid"},
    {"panel": "panel-B", "channel": "caption", "condition": "humid"},
    {"panel": "panel-B", "channel": "repository", "condition": null}
  ]
}
```

Labels are literal and case-sensitive; pad, control characters, and unresolved
placeholder labels are rejected. Use JSON `null` to explicitly mark a label
as unreported; omit a row only when that panel–channel declaration is absent.
Both must remain in the frozen denominator. Duplicate or out-of-roster
declarations and unexpected fields are invalid, rather than silently ignored.
Accepted inputs are regular UTF-8 JSON files of at most 8,000,000 bytes, with
2 to 512 panels, the same number of conditions, and 1 to 64 required channels.

The tool returns aggregate counts and one of:

- `HOLD_LABEL` (exit 1): Known declarations cannot hold simultaneously.
  Different labels on one panel or unanimous use of the same condition on
  two panels is enough. Conflicts take priority over incompleteness; a
  duplicate source or vote majority cannot resolve one.
- `HOLD_INCOMPLETE` (exit 1): Known declarations are jointly feasible, but
  some required declarations are absent or explicitly unknown. Even a
  logically forced missing label does not supply the missing declaration.
- `LABEL_CONSISTENT` (exit 0): Every required declaration is present and known,
  and the declared contrast is feasible.

Invalid input exits 2 without an aggregate receipt. The example yields
`HOLD_LABEL`, with one discordant panel and one explicitly unknown
declaration. The tool does not open outcome files, infer semantic aliases,
verify evidence independence, determine which channel is correct, or admit
a source for training or scoring. Review exact primary provenance before
using these receipts in any downstream quarantine decision.
