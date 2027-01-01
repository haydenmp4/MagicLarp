@echo off
setlocal
cd /d "%~dp0"
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "MASKFLOW_HOME=%LOCALAPPDATA%\MaskFlow"
echo MagicLarp 1.2.1 - Windows installation and repair
echo First install downloads several GB. Keep this window open.
if not exist "integration\MaskFlow.ofx.bundle\Contents\Win64\MaskFlow.ofx" (
 echo Extract the entire MagicLarp ZIP before running run.bat.
 goto fail
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 goto fail
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0integration\install.ps1"
if errorlevel 1 goto fail
echo Ready. Open Resolve, select MediaIn in Fusion, press Ctrl+Space and search for Magic Larp.
if /I not "%~1"=="--quiet" pause
exit /b 0
:fail
echo Installation stopped. Check the error above, close Resolve and rerun run.bat.
if /I not "%~1"=="--quiet" pause
exit /b 1
