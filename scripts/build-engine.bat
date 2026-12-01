@echo off
setlocal
REM ============================================================================
REM  build-engine.bat
REM  Configures and builds a Basalt engine tree for sm_120 with CUDA 13.5,
REM  MSVC 2022 and Ninja. Only the Flash-Next model is compiled.
REM
REM  Usage: build-engine.bat <engine source dir> [tests]
REM         tests = also build the test programs (BUILD_TESTING=ON)
REM  Exit code 0 = built, 1 = failed.
REM ============================================================================
set "SRC=%~1"
if "%SRC%"=="" (
    echo usage: build-engine.bat ^<engine source dir^> [tests]
    exit /b 1
)
set "TESTING=OFF"
if /i "%~2"=="tests" set "TESTING=ON"

set "CUDA13=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsall.bat"

if not exist "%SRC%\CMakeLists.txt" (
    echo No CMakeLists.txt under "%SRC%".
    exit /b 1
)
if not exist "%CUDA13%\bin\nvcc.exe" (
    echo CUDA 13.5 not found at "%CUDA13%".
    exit /b 1
)

REM MSVC x64 environment first, then CUDA 13.5 ahead of any older toolkit
call "%VCVARS%" x64 >nul || exit /b 1
set "CUDA_PATH=%CUDA13%"
set "PATH=%CUDA13%\bin\x64;%CUDA13%\bin;%PATH%"

echo === configure (%SRC%, BUILD_TESTING=%TESTING%) ===
cmake -S "%SRC%" -B "%SRC%\build" -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_CUDA_COMPILER="%CUDA13%\bin\nvcc.exe" ^
    -DCMAKE_CUDA_ARCHITECTURES=120 ^
    -DBUILD_TESTING=%TESTING% ^
    -DBASALT_MODELS=qwen4exp || exit /b 1

echo === build ===
cmake --build "%SRC%\build" -j || exit /b 1

echo === built: %SRC%\bin\basalt.exe ===
endlocal & exit /b 0
