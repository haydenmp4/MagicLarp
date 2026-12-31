@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
if errorlevel 1 (
 echo Setup failed. See the error above. Check your connection and free disk space.
 pause
 exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0integration\install.ps1"
if errorlevel 1 (
 echo Close Resolve and run setup.bat again.
 pause
 exit /b 1
)
echo Ready. Restart DaVinci Resolve and search Effects for Magic Larp.
if /I not "%~1"=="--quiet" pause
