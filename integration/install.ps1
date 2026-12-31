param([switch]$MachineOnly)
$ErrorActionPreference="Stop"
Set-Location -LiteralPath $PSScriptRoot
$bundle="MaskFlow.ofx.bundle\Contents\Win64"
if (-not $MachineOnly) {
    $runtime="$env:LOCALAPPDATA\MaskFlow"
    if (-not (Test-Path "$runtime\venv\Scripts\python.exe")) { throw "Run setup.bat first" }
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
if (-not $MachineOnly) {
    $current=[Environment]::GetEnvironmentVariable("OFX_PLUGIN_PATH","User")
    if (-not $current) { $current=[Environment]::GetEnvironmentVariable("OFX_PLUGIN_PATH","Machine") }
    if (($current -split ";") -notcontains $folder) {
        $updated=(@($current,$folder) | Where-Object { $_ }) -join ";"
        [Environment]::SetEnvironmentVariable("OFX_PLUGIN_PATH",$updated,"User")
    }
}
Write-Host "Installed Magic Larp at $dest. Search Open FX for Magic Larp on the next Resolve launch."
