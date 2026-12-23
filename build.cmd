@echo off
rem Compila il trainer con clang-cl (LLVM) e Ninja di Visual Studio. Uso: build.cmd [CARTELLA_BUILD]
setlocal
set VS=C:\Program Files\Microsoft Visual Studio\2022\Community
set BUILD=%~1
if "%BUILD%"=="" set BUILD=%USERPROFILE%\vstomp_lavoro\trainer\build
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set CM=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
"%CM%" -S "%~dp0." -B "%BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" -DCMAKE_CXX_COMPILER="C:/Program Files/LLVM/bin/clang-cl.exe" || exit /b 1
"%CM%" --build "%BUILD%" --parallel 6 || exit /b 2
