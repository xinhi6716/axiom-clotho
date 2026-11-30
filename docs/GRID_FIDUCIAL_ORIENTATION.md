# Check paired grid orientation without opening outcome maps

Run `python tools/check_grid_fiducial_orientation.py manifest.json` on an
independently frozen **metadata-only** manifest for two complete grids. For
example:

```json
{
  "schema_version": 1,
  "source_shape": [2, 3],
  "target_shape": [3, 2],
  "allowed_transforms": ["transpose", "rotate_90_cw", "rotate_90_ccw", "anti_transpose"],
  "source_fiducials": [{"id": "anchor-A", "coordinate": [0, 1]}],
  "target_fiducials": [{"id": "anchor-A", "coordinate": [1, 1]}]
}
```

Coordinates are zero-based `[row, column]`; row indices increase down and
column indices increase right. Each axis has at least two cells, and each
grid has at most 1,000,000 cells. Both rosters must contain exactly the same
literal independently linked physical IDs, each occupying a distinct in-bounds
position per grid. The caps and regular JSON file limit of 8,000,000 bytes do
not establish that the grids or anchor rosters are physically valid.

The required allowed-transform list is a nonempty subset of the following
names. Flips reverse the named index. For a source of R rows and C columns
at coordinate (r,c), the four axis-swapping transforms produce:

- `transpose`: (c,r)
- `rotate_90_cw`: (c,R−1−r)
- `rotate_90_ccw`: (C−1−c,r)
- `anti_transpose`: (C−1−c,R−1−r)

The other options are `identity`, `flip_rows`, `flip_columns`, and
`rotate_180` (both flips). The list must be set before outcome access.
Incompatible dimensions filter out a transform; every remaining transform
must satisfy all linked anchors simultaneously.

The report gives the counts before and after the anchor filter and the
number of source cells with the same image under every surviving transform
(zero if no transform survives). An ambiguous orientation can have some
invariant cells; this does not justify shrinking a planned scoring roster.
Exit 0 means exactly one survivor with at least one declared anchor.
Exit 1 covers impossible or ambiguous orientations and also a shape/policy-
only match without anchors, even if there is only one allowed candidate.
Exit 2 means invalid input. The report does not reveal anchors, cell
coordinates or the orientation itself, attest physical identity, or approve
scientific analysis. Do not pick orientations from values or scores.
