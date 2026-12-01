@echo off
setlocal
set "CUDA13=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
set "CUDA_PATH=%CUDA13%"
set "PATH=%CUDA13%\bin\x64;%CUDA13%\bin;%PATH%"
cmake -S L:\models\basalt-speculative -B L:\models\basalt-speculative\build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%CUDA13%\bin\nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=ON -DBASALT_MODELS=qwen4exp "-DBASALT_BATCH_IDENTITY_MODEL=L:/models/Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt" "-DBASALT_BATCH_IDENTITY_ARGS=--gpu;1" || exit /b 1
endlocal & exit /b 0
