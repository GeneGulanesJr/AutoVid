@echo off
rem Build/run environment for fframes on Windows: MSVC, the prebuilt FFmpeg 9 shared build in
rem .deps (see README "Windows"), and LLVM's libclang for bindgen. Usage:
rem   autovid\dev-env.cmd cargo run --release -p autovid-engine -- preview <project folder>
rem 2>nul: the Build Tools on this machine are not registered with the VS installer, so vcvars
rem complains that vswhere is missing; the environment it sets up is complete anyway.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || exit /b 1
rem Must be FFmpeg 9.0: 9.1's headers use CUDA types ffmpeg-sys-fframes 9.0.0 cannot bind (CUarray).
set "FFMPEG_DIR=%~dp0..\.deps\ffmpeg-9.0"
set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
rem the FFmpeg DLLs must be reachable when building (proc macros load them) and running
set "PATH=%FFMPEG_DIR%\bin;%USERPROFILE%\.cargo\bin;%PATH%"
%*
