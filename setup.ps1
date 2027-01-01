$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not [Environment]::Is64BitProcess) { throw "64-bit Windows is required" }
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
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    if ($name -eq "sam.zip") {
        # The pinned SAM archive contains four Unix links. Materialize
        # their targets as ordinary files without requiring Developer Mode.
        & $python -I -m zipfile -e $zip $dest
        if ($LASTEXITCODE) { throw "Extraction failed for $name" }
        $module = Join-Path $dest "sam2-$revision\sam2"
        foreach ($suffix in "b+","l","s","t") {
            $yaml = "sam2_hiera_$suffix.yaml"
            Copy-Item -LiteralPath "$module\configs\sam2\$yaml" -Destination "$module\$yaml" -Force
        }
        Set-Content -LiteralPath "$dest\sam2-$revision\.extracted" -Value $hash
    } else {
        & tar.exe -xf $zip -C $dest
        if ($LASTEXITCODE) { throw "Extraction failed for $name" }
    }
}

$env:MASKFLOW_HOME = $base
$env:UV_NO_CONFIG = "1"
$env:UV_HTTP_RETRIES = "3"
$missing = @("msvcp140.dll","msvcp140_1.dll","vcruntime140.dll","vcruntime140_1.dll") | Where-Object { -not (Test-Path "$env:SystemRoot\System32\$_") }
if ($missing) {
    Write-Host "Installing Microsoft Visual C++ x64 runtime. Windows may request administrator approval."
    $vc = Join-Path $base "VC_redist.x64.exe"
    $sha = "CC0FF0EB1DC3F5188AE6300FAEF32BF5BEEBA4BDD6E8E445A9184072096B713B"
    & curl.exe -fsSL --retry 3 --max-time 300 -o $vc "https://download.visualstudio.microsoft.com/download/pr/ced55bd0-7b56-4221-832d-ba87f2f40e8c/$sha/VC_redist.x64.exe"
    if ($LASTEXITCODE -or (Get-ArchiveHash $vc) -ne $sha -or (Get-AuthenticodeSignature $vc).Status -ne "Valid") { throw "Microsoft runtime verification failed." }
    $job = Start-Process -FilePath $vc -ArgumentList "/install /quiet /norestart" -WindowStyle Hidden -Wait -PassThru
    if ($job.ExitCode -eq 3010) { throw "Restart Windows when convenient, then rerun run.bat." }
    if ($job.ExitCode -ne 0) { throw "Microsoft runtime installation failed ($($job.ExitCode))." }
}

Write-Host "[1/5] Checking the private Python runtime"
$uv = "$base\bootstrap\uv-0.9.18.data\scripts\uv.exe"
$python = "$base\venv\Scripts\python.exe"
$env:UV_HTTP_TIMEOUT = "900"
$revision = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
function Install-Bootstrap {
    if ((Test-Path -LiteralPath $uv) -and (Get-ArchiveHash $uv) -eq "C2A8945544A94B91F5E9E2AEE1515719DB6460197F7A6F02AC3D238464E94159") { return }
    Get-VerifiedArchive "https://files.pythonhosted.org/packages/11/0b/50e13ebc1eedb36d88524b7740f78351be33213073e3faf81ac8925d0c6e/uv-0.9.18-py3-none-win_amd64.whl" "uv.zip" "c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9" "bootstrap" "uv-0.9.18.data\scripts\uv.exe"
}
if (-not (Test-Path -LiteralPath $python)) {
    Install-Bootstrap
    & $uv venv --managed-python --python 3.11.14 "$base\venv"
    if ($LASTEXITCODE) { throw "Python installation failed" }
}
Write-Host "[2/5] Checking installed Python packages and PyTorch"
$probe = @'
import hashlib, importlib.metadata as md, json, pathlib, sys
if sys.version_info[:3] != (3,11,14):
    sys.exit("Unexpected Python version in MagicLarp's private runtime.")
def check(name, expected):
    try:
        dist = md.distribution(name)
        if dist.version != expected or not dist.files:
            return False
        if name == "sam-2":
            origin = json.loads(dist.read_text("direct_url.json") or "{}")
            if not origin.get("url", "").rstrip("/").endswith("/sam2-" + sys.argv[1]):
                return False
        for item in dist.files:
            if item.size is None or str(item).endswith(".pyc"):
                continue
            path = item.locate()
            if path.stat().st_size != item.size:
                return False
            if name == "sam-2" and str(item).startswith("sam2/") and item.hash:
                import base64
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
                if digest.rstrip(b"=").decode() != item.hash.value:
                    return False
        return True
    except (OSError, ValueError, md.PackageNotFoundError):
        return False
for line in pathlib.Path("requirements.txt").read_text().splitlines() + ["sam-2==1.0"]:
    if "==" in line and not line.startswith("#"):
        name, expected = line.strip().split("==")
        if not check(name, expected):
            try:
                installed = md.version(name) == expected
            except md.PackageNotFoundError:
                installed = False
            print(("!" if installed else "") + name)
'@
$result = @($probe | & $python -I - $revision)
if ($LASTEXITCODE) { throw "Private Python environment check failed" }
$needed = @($result | ForEach-Object { $_.TrimStart('!') })
function Get-RepairFlags($packages) {
    foreach ($package in $packages) {
        if ($result -contains "!$package") { "--reinstall-package"; $package }
    }
}
$cuda = @($needed | Where-Object { $_ -in "torch","torchvision" })
$others = @($needed | Where-Object { $_ -notin "torch","torchvision","sam-2" })
if ($cuda.Count) {
    Install-Bootstrap
    $pins = foreach ($name in $cuda) { Get-Content requirements.txt | Where-Object { $_.StartsWith("$name==") } }
    $repair = @(Get-RepairFlags $cuda)
    $index = "https://download.pytorch.org/whl/cu128"
    $wheel = Join-Path $base "torch-2.7.1+cu128-cp311-cp311-win_amd64.whl"
    $localWheel = $false
    if ("torch" -in $cuda -and !$env:UV_OFFLINE) {
        $torchRepair = @(Get-RepairFlags @("torch"))
        & $uv pip install --offline --python $python --no-deps @torchRepair --index-url $index "torch==2.7.1+cu128"
        if ($LASTEXITCODE) {
            & $python -m app.downloads $base
            if ($LASTEXITCODE) { throw "PyTorch download interrupted. Run run.bat again to resume." }
            $localWheel = $true
        }
        $pins = @($pins | Where-Object { $_ -notlike "torch==*" })
        if ($localWheel) { $pins += $wheel }
        else { $repair = @(Get-RepairFlags @("torchvision")) }
    }
    if (@($pins).Count) {
        & $uv pip install --python $python --no-deps @repair --index-url $index @pins
        if (!$LASTEXITCODE -and $localWheel) { Remove-Item -LiteralPath $wheel -Force }
    }
    if ($LASTEXITCODE) { throw "CUDA wheel installation failed" }
}
if ($others.Count) {
    Install-Bootstrap
    $pins = foreach ($name in $others) { Get-Content requirements.txt | Where-Object { $_.StartsWith("$name==") } }
    $repair = @(Get-RepairFlags $others)
    & $uv pip install --python $python --no-deps @repair @pins
    if ($LASTEXITCODE) { throw "Dependency installation failed" }
}
if (!$cuda.Count -and !$others.Count) { Write-Host "Python packages and PyTorch already installed." }
Write-Host "[3/5] Checking SAM 2.1"
if ($needed -contains "sam-2") {
    Install-Bootstrap
Get-VerifiedArchive "https://codeload.github.com/facebookresearch/sam2/zip/$revision" "sam.zip" "fe93082a71a885a427894b1eab76341768781b6b58a298a0717e03862097d137" "source-win" "sam2-$revision\.extracted"
$env:SAM2_BUILD_CUDA = "0"
$repair = @(Get-RepairFlags "sam-2")
& $uv pip install --python $python --no-deps @repair --no-build-isolation "$base\source-win\sam2-$revision"
if ($LASTEXITCODE) { throw "SAM 2 build failed" }
} else { Write-Host "SAM 2.1 already installed." }
if ($needed.Count) {
& $uv pip check --python $python
if ($LASTEXITCODE) { throw "Incompatible package versions" }

}
Write-Host "[4/5] Checking FFmpeg and FFprobe"
$bin = "$base\video\ffmpeg-9.1-essentials_build\bin"
if ((Test-Path "$bin\ffmpeg.exe") -and (Test-Path "$bin\ffprobe.exe") -and
    (Get-ArchiveHash "$bin\ffmpeg.exe") -eq "ED8F66CB877087A96F5BBB40A2944F0E764F2AD8870D5CB647360D912E62BC07" -and
    (Get-ArchiveHash "$bin\ffprobe.exe") -eq "DF0199F606FAA88E9AD192732A7C3987ACFB647663534C297772E17730611A08") {
    Write-Host "Verified installed FFmpeg and FFprobe."
} else {
Get-VerifiedArchive "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip" "ffmpeg.zip" "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd" "video" "ffmpeg-9.1-essentials_build\bin\ffprobe.exe"
}
Write-Host "[5/5] Checking GPU, decoder and SAM 2.1 Tiny, Small, Base Plus and Large checkpoints"
& $python -m app.runtime --install
if ($LASTEXITCODE) { throw "Runtime check failed" }
& $python -m app.subject
if ($LASTEXITCODE) { throw "Runtime check failed" }
