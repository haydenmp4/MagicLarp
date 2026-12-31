# Runtime and notices

## Compatibility and installation

The target is Windows 11 x64. The [official SAM 2 repository](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) requires Python 3.10+, torch 2.5.1+ and torchvision 0.20.1+. Its preferred Windows development route uses WSL. MaskFlow uses native Windows wheels and disables the optional compiled connected-components extension with SAM2_BUILD_CUDA=0. Prediction still uses CUDA. The adapter turns off SAM's optional postprocessing and provides reversible OpenCV controls.

- setup.ps1 bootstraps [uv 0.9.18](https://pypi.org/project/uv/0.9.18/) and managed CPython 3.11.14. The uv wheel, pinned SAM source zip, Gyan FFmpeg 9.1 essentials archive and downloaded checkpoints are checked by SHA-256. A mismatch stops setup. GitHub may regenerate archives. Review changed bytes against the pinned upstream revision before updating hashes.
- [PyTorch's matching wheel table](https://pytorch.org/get-started/previous-versions/) pairs torch 2.7.1 and torchvision 0.22.1 with CUDA 12.8. The NVIDIA driver on the test PC supports these wheels. No separate CUDA toolkit is used. The CUDA wheels also run the CPU path. The Python environment is isolated in the user's local app data. See requirements.txt and setup.ps1 for the complete direct and transitive pins. PySide6 Essentials contains the needed Qt modules. PyAV uses FFmpeg libraries to decode specific presentation timestamps without spawning a process for each frame. FFprobe and the separate FFmpeg CLI handle stream inspection and movie encoding.
- [FFmpeg Windows builds](https://www.gyan.dev/ffmpeg/builds/) are fetched separately. The extracted release contains LICENSE, README and documentation. Input and codec support depend on the build.
- The official Meta checkpoint host is dl.fbaipublicfiles.com/segment_anything_2/092824. Hashes were checked against the model file metadata for [Small](https://huggingface.co/facebook/sam2.1-hiera-small/blob/main/sam2.1_hiera_small.pt), [Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/blob/main/sam2.1_hiera_tiny.pt), [Base Plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus/blob/main/sam2.1_hiera_base_plus.pt) and [Large](https://huggingface.co/facebook/sam2.1-hiera-large/blob/main/sam2.1_hiera_large.pt). Setup downloads all four models. No remote code or API is needed during editing.
- In a standard installation the interpreter is %LOCALAPPDATA%\MaskFlow\venv\Scripts\python.exe. The source, FFmpeg and model files live next to the venv. uv's managed Python and download cache use its per-user locations. Run tests.bat to check imports, runtime compatibility and actual inference. For an isolated prompt check use that interpreter with -m tests.sample.

## Notices

The native MaskFlow binary was built with Visual Studio Community and the OpenFX headers provided with Resolve. See the [OpenFX BSD notice](OpenFX-LICENSE.md). The SDK headers and compiler are not bundled.

MaskFlow is independent of Blackmagic Design and Meta. All product names belong to their respective owners. The source bundle contains application code and tests. Third-party binaries, Python distributions and model weights are installed separately. Keep the packaged notices with their distributions.

- Meta SAM 2 code and checkpoints are under Apache 2.0. See [SAM 2 license](SAM2-LICENSE) and [cc_torch notice](SAM2-LICENSE_cctorch). The video state adapter in app/segmentation.py follows the pinned SAM2VideoPredictor state structure with a lazy frame provider. Copyright Meta Platforms, Inc. and affiliates. The full upstream source and license files are retained under source.
- PyTorch and torchvision include their BSD-style licenses and third-party notices. PySide6 and Shiboken are separate dynamically loaded Qt for Python wheels. Keep their LGPL/GPL license texts and notices with the wheels. See [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html).
- OpenCV, NumPy, PyAV, Pillow, FFmpeg libraries, uv, CPython, Hydra and other dependencies retain their upstream licenses in their distributions. See the venv's Lib/site-packages distribution metadata, wheel licenses, CPython's LICENSE, uv's extracted distribution and the video directory. The Gyan essentials executable is GPL software. See [FFmpeg licensing](https://ffmpeg.org/legal.html).
- This launcher distribution does not bundle these third-party executables. Audit notices, corresponding source obligations, Qt replacement and codec requirements before distributing a bundled installer.

## Magic Larp 2.0 subject guidance

The optional CPU detector uses the existing pinned torchvision 0.22.1+cu128 package and its [SSDLite320 MobileNetV3 COCO checkpoint](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth). Setup verifies SHA-256 a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2. Weights stay in the local runtime and are excluded from the archive. Face guidance reads the frontal face cascade shipped with the pinned OpenCV distribution. No runtime model downloads. 
