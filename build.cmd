@echo off
rem SPDX-FileCopyrightText: 2026 IllusionFpv
rem Builds Bolt with clang-cl (LLVM) and Visual Studio's Ninja. Usage: build.cmd [BUILD_FOLDER] [MODULES_FOLDER]
rem BUILD_FOLDER: default build\ next to this file. MODULES_FOLDER: more modules, besides modules\ (modules/AGENTS.md)
setlocal
set VS=
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if "%VS%"=="" echo Visual Studio with the C++ tools not found & exit /b 1
set BUILD=%~1
if "%BUILD%"=="" set BUILD=%~dp0build
set MODULES=
if not "%~2"=="" set MODULES=%~f2
if defined MODULES set MODULES=%MODULES:\=/%
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set CM=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
"%CM%" -S "%~dp0." -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBOLT_MODULES_DIR:PATH="%MODULES%" -DCMAKE_C_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" -DCMAKE_CXX_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" || exit /b 1
"%CM%" --build "%BUILD%" --parallel 6 || exit /b 2
