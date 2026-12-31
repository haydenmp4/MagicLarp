@echo off
setlocal
cd /d "%~dp0"
set "QT_QPA_PLATFORM=offscreen"
set "PY=%LOCALAPPDATA%\MaskFlow\venv\Scripts\python.exe"
"%PY%" -m app.runtime || exit /b 1
"%PY%" -m unittest -v tests.media tests.view tests.ai tests.output tests.desktop tests.stress tests.native_export tests.continuity tests.transport tests.mask_v2 tests.hybrid3
exit /b %errorlevel%

