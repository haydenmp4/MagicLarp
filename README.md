# MagicLarp

Select a subject in DaVinci Resolve, track it through a shot, and turn the selection into a transparent cutout or a grayscale matte. MagicLarp runs inside Fusion as an OpenFX effect. SAM 2.1 processes frames locally.

**[Download MagicLarp 1.1 for Windows x64](https://github.com/haydenmp4/MagicLarp/releases/download/v1.1/MagicLarp-1.1-Windows-x64.zip)** · [Release notes](https://github.com/haydenmp4/MagicLarp/releases/tag/v1.1) · [Controls and troubleshooting](docs/GUIDE.md)

## New in 1.1

Frozen masks can now survive project restarts. A new **Fill tiny holes** switch clears small speckles automatically. [Read the changelog and upgrade steps](CHANGELOG.md).

## Install

Designed for **Windows 11 x64** and DaVinci Resolve with Fusion. An NVIDIA GPU with a CUDA-compatible driver is recommended. CPU inference is available and slower.

1. Download the Windows ZIP above. GitHub’s automatic source archives require a native build.
2. Extract the entire folder. Save your work and quit Resolve before installation.
3. Run **setup.bat** in the extracted folder. Keep the window open until it says **Ready**. Initial setup needs internet access and downloads several gigabytes of dependencies and models.
4. Launch Resolve and open your clip on the **Fusion** page.

Setup installs a private runtime under `%LOCALAPPDATA%\MaskFlow` and adds its OFX directory to your user plug-in search path. Editing works offline. **Magic Larp** is the search name in Fusion. The 1.1 release contains internal build 3.14.

## Make your first cutout

1. Select **MediaIn**, press **Ctrl+Space**, and add **Magic Larp**. Check that the flow reads **MediaIn → Magic Larp → MediaOut**.
2. Select the effect and press **1** or **2** to display it in a viewer. Enable viewer controls.
3. Find a frame with a clear view of the subject. Click **Set reference frame**.
4. Use **Add dot** on the subject and **Remove dot** on unwanted background. The colored preview shows the selection.
5. Play forward or backward from the reference. Check the edges in **View → Matte**.
6. Click **Keep selected** for a cutout. Once the section has rendered, use **Freeze playback** and save the project to reuse the masks after reopening.

## Explore the project

| Folder | Contents |
| --- | --- |
| [docs](docs/) | [User guide](docs/GUIDE.md) and [dependencies and notices](docs/DEPENDENCIES.md) |
| [integration](integration/) | Native OpenFX effect, CUDA kernels, viewer controls and installer |
| [app](app/) | Local segmentation worker, tracking and matte refinement |
| [tests](tests/) | Regression tests and optional offline experiments |

## Build from source

Install Visual Studio with the C++ desktop workload and the Resolve OpenFX 1.4 headers at the path in [build.bat](integration/build.bat). From the repository root, run `integration\build.bat`, then `setup.bat`. Run `tests.bat` after setup. Some optional benchmarks need separate local datasets.

The project retains the internal MaskFlow name for compatibility. MagicLarp is independent of Blackmagic Design and Meta.
