@echo off
setlocal
cd /d "%~dp0"
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "INC=%ProgramData%\Blackmagic Design\DaVinci Resolve\Support\Developer\OpenFX\OpenFX-1.4\include"
if /i "%~1"=="check" (
 cl /nologo /std:c++17 /O2 /EHsc /W4 /I"%INC%" check.cpp opengl32.lib gdi32.lib shell32.lib
 if errorlevel 1 exit /b 1
 exit /b 0
)
if not exist "%INC%\ofxImageEffect.h" exit /b 1
set "OUT=MaskFlow.ofx.bundle\Contents\Win64"
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /std:c++17 /O2 /MT /EHsc /W4 /LD /I"%INC%" MaskFlow.cpp shell32.lib opengl32.lib user32.lib comdlg32.lib /link /OUT:"%OUT%\MaskFlow.ofx" /IMPLIB:MaskFlow.lib
exit /b %errorlevel%
