# A2b Panel-Face Correspondence Evidence Pack

This pack defines the Lane B evidence structure for the Q2 registration gate. It
does not supply clicked evidence yet.

Files:

- `docs/development/a2b-panel-face-correspondence-pack.json` is the
  machine-readable pack for the five A2 validation frames.
- `docs/development/validate_a2b_correspondence_pack.py` checks that the pack
  keeps five frames, uses `method = "correspondences"`, and exposes 8-12 planned
  panel-face slots per frame across near/mid/far and left/right.

Current evidence status:

- Filename stems match for each RGB/thermal pair, giving a filename delta of
  `0.0 ms`.
- Hardware or capture-metadata bounded-offset evidence is still missing, so
  every frame remains Q2-incomplete.
- Each frame has 12 planned correspondence slots. All `rgb_xy_px` and
  `thermal_xy_px` fields are `null` and marked `missing_hitl_click`.

When HITL evidence is collected, fill only directly observed panel-face points:
panel corners, grid intersections, or rail intersections visible in both RGB and
thermal. The generated click sheets at
`docs/development/a2b-click-sheets/index.html` keep one selected-slot fragment
and an all-completed-clicks export for each frame. The completed-clicks export is
a JSON array of records shaped for the import helper. Schematic fields:

```json
[
  {
    "frame_id": "thermal/<frame-stem>",
    "slot_id": "<slot-id>",
    "rgb_xy_px": [123, 456],
    "thermal_xy_px": [78, 90]
  }
]
```

After import, completed points export into the existing config shape:

```json
{
  "register": {
    "method": "correspondences",
    "correspondences": [[rgb_x, rgb_y, thermal_x, thermal_y]]
  }
}
```

Do not mark A2b complete until the five frames have bounded timing evidence and
enough clicked correspondences for the Q2 gate artifact to report reprojection
metrics by populated depth band.
