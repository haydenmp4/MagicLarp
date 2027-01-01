# Getting a clean mask

[Back to installation](../README.md#install)

## Edit the selection

| Control | What it does |
| --- | --- |
| Add dot | Includes a missed part while keeping the existing selection. |
| Remove dot | Excludes an unwanted region. Click inside a gap to mark background. |
| Delete dot | Deletes a point you placed. The selection can change in either direction. |
| Keep selected | Leaves the selected area visible and makes the background transparent. |
| Remove selected | Makes the selected area transparent. |

## Track movement

Start with **Balanced** and **Accuracy 5**. Higher accuracy requests more AI checks and can slow processing. Leave **Occlusion recovery** on for hands, limbs and enclosed gaps. Track consecutive frames from a clear reference. If a part disappears, unfreeze playback and add a point where it becomes visible again.

## Save a finished track

Play the range in Fusion, click **Freeze playback**, check the frame count and save the project. After reopening, **Advanced → Check mask status** should report **Frozen** on saved frames. [Upgrade and backup instructions](../CHANGELOG.md).

## Check edges

**Fill tiny holes** is enabled by default. Switch it off to keep small openings like mesh or lace. Leave the separate **Fill holes (px)** slider at zero.

Use **View → Matte** to inspect the mask. White areas are selected. Black areas are excluded. For openings between arms and clothing, keep **Fill holes (px)** and **Grow / shrink** at zero. Try **Finger gaps and thin details** at 65. Higher values can remove fine foreground details. **Auto edge cleanup** helps reduce background color along the outline.

## Troubleshoot

- **Effect missing** — Run **run.bat** and confirm setup completed and reopen Resolve. Search for Magic Larp with the space.
- **Points missing** — Display the effect in a viewer, select the node and enable viewer controls.
- **Old selection remains** — Choose **Unfreeze playback** before editing the mask.
- **Playback is slow** — Try Fast while editing. Freeze playback after the frames have rendered.
- **Tracking jumps** — Choose a clearer reference or add a correction near the first incorrect frame. Motion blur, occlusions and tiny details can still require manual correction.
