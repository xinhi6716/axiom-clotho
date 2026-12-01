# Check joint support on two declared process axes

Run `python tools/audit_rram_descriptor_hull.py descriptors.json`:

```json
{"schema":"rram-descriptor-hull-v1","axes":["thickness_nm","temperature_c"],"fit":[{"unit":"a","coordinates":["10","200"]},{"unit":"b","coordinates":["20","200"]},{"unit":"c","coordinates":["10","300"]}],"evaluate":[{"unit":"held","coordinates":["19","290"]}]}
```

Specify exactly two prespecified ordered numerical descriptors, in fixed units.
The tool makes the exact convex hull and marginal bounds using declared fit
units only. It uses no outcomes and rejects repeated unit IDs within or across
splits. Distinct fit units may share the same coordinates. Every evaluation
unit receives a status: outside, on the boundary, or strictly in the hull's
two-dimensional interior. For point and line hulls, all supported queries are
labeled boundary, since neither has two-dimensional interior. Marginal-only
counts distinguish cases like the example, where each coordinate is in its
fit range but their combination is outside the training hull.

Do not select axes or refit scaling after viewing evaluation outcomes. The
digest binds exact input bytes; it does not authenticate the acquisition
protocol or physical units. No process or device independence is inferred.
Convex support can include holes and unmanufacturable recipes and does not
prove physical compatibility, accuracy, or permission to interpolate. This
is a metadata audit, not a method for resolving absent coordinates, categorical
conditions, or higher-dimensional support.
