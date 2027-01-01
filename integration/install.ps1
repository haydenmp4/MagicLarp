param([switch]$MachineOnly)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$bundle="MaskFlow.ofx.bundle\Contents\Win64"
if (-not $MachineOnly) {
    $runtime="$env:LOCALAPPDATA\MaskFlow"
    if (-not (Test-Path "$runtime\venv\Scripts\python.exe")) { throw "Run run.bat first" }
    $worker="$runtime\resolve\app"
    New-Item -Path $worker -ItemType Directory -Force | Out-Null
    foreach ($name in "__init__.py","points.py","hybrid.py","contours.py","gaps.py","ofx_worker.py","ofx_export.py","export.py","segmentation.py","mask_quality.py","subject.py","trt_adapter.py","refinement.py","tracking.py","project.py","video.py","runtime.py") {
        Copy-Item -LiteralPath "..\app\$name" -Destination $worker -Force
    }
}
if ($MachineOnly) {
    $dest="$env:CommonProgramFiles\OFX\Plugins\$bundle"
} else {
    $folder="$runtime\OFX"
    $dest="$folder\$bundle"
}
New-Item -Path $dest -ItemType Directory -Force | Out-Null
Copy-Item -LiteralPath "$bundle\MaskFlow.ofx" -Destination $dest -Force
function Get-PluginDigest($path) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes((Join-Path $path "MaskFlow.ofx")))) }
    finally { $sha.Dispose() }
}
if ((Get-PluginDigest $dest) -ne (Get-PluginDigest (Join-Path $PSScriptRoot $bundle))) { throw "Installed plugin verification failed" }
if (-not $MachineOnly) {
    Push-Location "$runtime\resolve"
    try {
        & "$runtime\venv\Scripts\python.exe" -E -s -c "import ctypes,sys,app.ofx_worker,app.ofx_export; lib=ctypes.CDLL(sys.argv[1]); assert lib.OfxGetNumberOfPlugins()==1" "$dest\MaskFlow.ofx"
        if ($LASTEXITCODE) { throw "Plugin or worker loading failed." }
    } finally { Pop-Location }
    if ($env:MAGICLARP_TEST_NO_REGISTER -eq '1') { return }
    $current=[Environment]::GetEnvironmentVariable("OFX_PLUGIN_PATH","User")
    if (-not $current) { $current=[Environment]::GetEnvironmentVariable("OFX_PLUGIN_PATH","Machine") }
    if (($current -split ";") -notcontains $folder) {
        $updated=(@($current,$folder) | Where-Object { $_ }) -join ";"
        [Environment]::SetEnvironmentVariable("OFX_PLUGIN_PATH",$updated,"User")
    }
}
Write-Host "Installed Magic Larp at $dest. Search Open FX for Magic Larp on the next Resolve launch."
