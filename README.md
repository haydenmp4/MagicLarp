# MagicLarp

Select a subject in DaVinci Resolve, track it through a shot, and turn the selection into a transparent cutout or a grayscale matte. MagicLarp runs inside Fusion as an OpenFX effect. SAM 2.1 processes frames locally.

**[Download MagicLarp 1.3 for Windows x64](https://github.com/haydenmp4/MagicLarp/releases/download/v1.3/MagicLarp-1.3-Windows-x64.zip)** · [Release notes](https://github.com/haydenmp4/MagicLarp/releases/tag/v1.3) · [Controls and troubleshooting](docs/GUIDE.md)

## Install on Windows 11 x64

1. Download the Windows ZIP above and extract the **entire folder**.
2. Save your work and quit DaVinci Resolve.
3. Double-click **run.bat**. Approve the Microsoft Visual C++ runtime installer if prompted. Keep the window open until **Ready** appears.
4. Open Resolve and follow the steps below.

The same command installs, updates or repairs MagicLarp. It checks the private installation first and skips matching packages, models and plugin files. The Visual C++ runtime is checked system-wide. Python packages from other apps stay separate. It sets up private Python, PyTorch, SAM 2.1, models, video tools and the compiled plugin. First setup downloads several GB. Setup uses up to four connections for PyTorch and SAM models. If interrupted, rerun **run.bat** to resume completed pieces. Editing works offline. You still need Resolve and your graphics driver. NVIDIA CUDA is recommended, with CPU fallback available.

The private runtime lives under `%LOCALAPPDATA%\MaskFlow`. The 1.3 installer includes Fusion build 3.14. [Changelog](CHANGELOG.md)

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
