# MagicLarp 1.3

## Faster Windows setup

- PyTorch and the four SAM 2.1 models can download in up to four pieces at once. Setup displays progress and average download speed.
- If interrupted, extract once and rerun **run.bat** from that folder. Completed pieces are reused and the full file is checked against its SHA-256 before installation.
- Setup still skips matching installed components and checks the local PyTorch package cache first. Servers without range support use a single transfer.

Download **MagicLarp-1.3-Windows-x64.zip**, extract the entire folder and run **run.bat**. Existing working installations do not need this installer-only update. The total first-install download is still several GB. Speed depends on your connection and the download servers.

# MagicLarp 1.2.1

## Smarter setup and repair

- **run.bat** checks pinned Python package versions and installed file sizes before calling the package manager. Matching PyTorch and torchvision installations are reused.
- A matching, intact SAM 2.1 installation skips the source download and rebuild. Verified FFmpeg and FFprobe work even if the installer archives have been removed.
- Existing model weights are checked by SHA-256. Unchanged OpenFX and worker files are left in place.
- The Microsoft Visual C++ prerequisite is checked system-wide. Python packages and video tools are checked inside MagicLarp’s private environment to avoid conflicts with other software.

## Install or update

Download **MagicLarp-1.2.1-Windows-x64.zip**, extract it, save your work, quit Resolve and double-click **run.bat**. A first install still needs several GB of downloads. This installer replaces 1.2 and keeps the same Fusion build 3.14.

# MagicLarp 1.2

## One-step Windows installation

1. Download **MagicLarp-1.2-Windows-x64.zip** from Assets and extract the entire folder.
2. Save your work and quit Resolve. Double-click **run.bat**. Allow the Microsoft runtime installer if Windows asks.
3. Wait for **Ready**, then open Resolve. In Fusion select MediaIn, press **Ctrl+Space** and search for **Magic Larp**.

First setup needs internet access and several gigabytes of downloads. DaVinci Resolve and graphics drivers are separate. NVIDIA CUDA is recommended. CPU fallback is available.

## Changelog

- Added a single installer for the private Python environment, PyTorch, SAM 2.1, four segmentation checkpoints, subject detector, FFmpeg, FFprobe and native OpenFX plugin.
- Added automatic setup of the Microsoft Visual C++ x64 runtime when required DLLs are missing.
- Fixed Windows extraction of SAM configuration files without requiring Developer Mode.
- Included the compiled plugin in GitHub source downloads. No compiler or separate Python installation is required.
- Added plugin and worker load checks before reporting success. Run **run.bat** again to retry an interrupted installation. **setup.bat** remains a compatible shortcut.

This is an installer update. The Fusion effect remains build 3.14.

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
