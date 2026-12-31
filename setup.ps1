$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not [Environment]::Is64BitOperatingSystem) { throw "64-bit Windows is required" }
$base = Join-Path $env:LOCALAPPDATA "MaskFlow"
New-Item -ItemType Directory -Path $base -Force | Out-Null

function Get-ArchiveHash($path) {
    $algorithm = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($path)
    try { return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace("-", "") }
    finally { $stream.Dispose(); $algorithm.Dispose() }
}

function Get-VerifiedArchive($url, $name, $hash, $directory, $testFile) {
    $zip = Join-Path $base $name
    $dest = Join-Path $base $directory
    if (-not (Test-Path -LiteralPath $zip) -or (Get-ArchiveHash $zip) -ne $hash) {
        & curl.exe -fL --retry 2 --max-time 900 -o $zip $url
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
    }
    if ((Get-ArchiveHash $zip) -ne $hash) { throw "SHA256 mismatch for $name" }
    if (-not (Test-Path -LiteralPath "$dest\$testFile")) {
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        & tar.exe -xf $zip -C $dest
        if ($LASTEXITCODE) { throw "Extraction failed for $name" }
    }
}

Write-Host "[1/5] Checking the private Python runtime"
Get-VerifiedArchive "https://files.pythonhosted.org/packages/11/0b/50e13ebc1eedb36d88524b7740f78351be33213073e3faf81ac8925d0c6e/uv-0.9.18-py3-none-win_amd64.whl" "uv.zip" "c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9" "bootstrap" "uv-0.9.18.data\scripts\uv.exe"
$uv = "$base\bootstrap\uv-0.9.18.data\scripts\uv.exe"
$python = "$base\venv\Scripts\python.exe"
$env:UV_HTTP_TIMEOUT = "900"
if (-not (Test-Path -LiteralPath $python)) {
    & $uv venv --managed-python --python 3.11.14 "$base\venv"
    if ($LASTEXITCODE) { throw "Python installation failed" }
}
Write-Host "[2/5] Installing PyTorch CUDA 12.8 and desktop dependencies (several GB)"
& $uv pip install --python $python --no-deps --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128 torchvision==0.22.1+cu128
if ($LASTEXITCODE) { throw "CUDA wheel installation failed" }
& $uv pip install --python $python -r requirements.txt
if ($LASTEXITCODE) { throw "Dependency installation failed" }

Write-Host "[3/5] Building Meta SAM 2.1 without the optional native extension"
$revision = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
Get-VerifiedArchive "https://codeload.github.com/facebookresearch/sam2/zip/$revision" "sam.zip" "fe93082a71a885a427894b1eab76341768781b6b58a298a0717e03862097d137" "source" "sam2-$revision\setup.py"
$env:SAM2_BUILD_CUDA = "0"
& $uv pip install --python $python --no-deps --no-build-isolation "$base\source\sam2-$revision"
if ($LASTEXITCODE) { throw "SAM 2 build failed" }
& $uv pip check --python $python
if ($LASTEXITCODE) { throw "Incompatible package versions" }

Write-Host "[4/5] Checking FFmpeg and FFprobe"
Get-VerifiedArchive "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip" "ffmpeg.zip" "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd" "video" "ffmpeg-9.1-essentials_build\bin\ffprobe.exe"
Write-Host "[5/5] Checking GPU, decoder and SAM 2.1 Tiny, Small, Base Plus and Large checkpoints"
& $python -m app.runtime --install
if ($LASTEXITCODE) { throw "Runtime check failed" }
& $python -m app.subject
if ($LASTEXITCODE) { throw "Runtime check failed" }
