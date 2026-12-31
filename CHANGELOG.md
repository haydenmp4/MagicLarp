# MagicLarp 1.1

## Changelog

### Frozen playback survives reopening

- **Freeze playback** now saves compressed masks on disk. Save the Resolve project after freezing to keep the link. Reopening loads only the masks needed for playback.
- Long tracks can use temporary disk space when they exceed the memory budget. A freeze supports up to 12,000 frames or 4 GiB of compressed masks.
- Freeze again after tracking more frames with matching settings to extend a saved selection. Missing or damaged frames fall back to live rendering.

### Cleaner cutouts

- **Refine matte → Fill tiny holes** is on by default. It fills isolated speckles while protecting larger openings, long gaps and Remove dots on the marked frame.
- To preserve tiny openings, turn the switch off and leave **Fill holes (px)** at zero. The same controls apply to full-source exports.

## Upgrading from 1.0

Previous freezes lived in memory. For each older frozen selection, click **Unfreeze playback**, play the section once from the reference frame, click **Freeze playback**, then **save the project**.

Frozen masks live in `%LOCALAPPDATA%\MaskFlow\frozen-v1`. Include that folder in backups or copy it when moving projects to another PC. Unfreeze before changing the source, timing or framing.

## 1.0

[Initial Windows release](https://github.com/haydenmp4/MagicLarp/releases/tag/v1.0) with SAM 2.1 selection and tracking in Fusion.
