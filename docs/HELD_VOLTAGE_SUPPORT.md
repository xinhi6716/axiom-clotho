# Freeze paired voltage support before comparing held-device predictors

Run `python tools/audit_held_voltage_support.py manifest.json` to check a
prospectively declared common scoring denominator. The manifest must contain
only identifiers and voltage metadata, never response values:

```json
{
  "schema_version": 1,
  "voltage_unit": "V",
  "minimum_other_devices": 2,
  "training": [
    {"device": "A", "slot": "one", "intervals": [["0", "1"], ["2", "3"]]},
    {"device": "B", "slot": "one", "intervals": [["0", "1"]]},
    {"device": "C", "slot": "two", "intervals": [["0", "3"]]}
  ],
  "held": [
    {"device": "A", "slot": "one", "voltages": ["0.5", "2", null]},
    {"device": "D", "slot": "one", "voltages": ["0.5", "2"]}
  ]
}
```

Freeze the literal device/slot keys, independently known same-trace
interpolation brackets and complete query positions before looking at errors.
Every query remains counted (including repeated voltages and explicit
`null` represented missing voltage); a missing measurement without a
declared position cannot be detected. Intervals are closed and may be
disconnected. Voltages are exact signed decimal strings without
exponents, already in V; the check never infers a bracket from its
observed endpoints, bridges undeclared gaps, clamps, predicts, or scores.

For each query, remove **all** traces for its held physical-device ID from
both arms. The pooled arm may use any slot on other devices; the conditioned
arm may use only the matching literal slot. Each arm uses the same minimum
number of **distinct** other devices, not the number of covering traces.
A query belongs to a paired comparison only if both arms satisfy that floor.
The aggregate keeps pooled-only, neither-supported, and missing points
in the declared denominator, plus the number of held devices with full,
partial, or no paired support. The two arms should only be compared on
identical jointly supported positions (or both should decline unsupported
queries); do not change the declared population and call the subset a
full-device result.

Exit 0 means every declared query is paired-supported, exit 1 gives a
valid but incomplete aggregate, and exit 2 means an invalid manifest.
This is a metadata-based audit, not evidence for the correctness of the
declared identity, slot, measurement units, independence, brackets,
measurement physics, or predictive usefulness.

## Check that alternate-slot donors exist (v2)

Set `"schema_version": 2` and add a predeclared positive integer
`"minimum_alternate_devices"` to the same manifest. On each jointly
supported position, an alternate donor is an **other physical device**
with at least one covering bracket from a nonmatching slot. If that
device has multiple nonmatching slots, count it once. It can also count
in the matched arm if it has a covering bracket there. Pooled count
minus matched count is therefore not the alternate count. This check
does not change either arm's support rules or introduce extrapolation.

The v2 receipt retains all v1 counts and classifies every query into
`alternate_support`: `meets_floor`, `zero`, `below_floor` (positive but
insufficient), or `not_paired` (includes missing voltage). The separate
`informative_support_by_device` reports whether full, partial, or no
planned queries on each held device satisfy both floors. Exit 0 now
requires every query to satisfy both floors; exit 1 is a valid but
incomplete receipt, and exit 2 still means malformed. The v1 command and
receipt are unchanged. If no alternate donor exists, pooled and matched
bracket-based predictions using the same within-slot rule and equal
device weights cannot discriminate the addition of alternate slots there.
Positive alternate support only makes a contrast possible; it does not
establish different predictions, a benefit, or a physical slot effect.
