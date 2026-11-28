@echo off
setlocal EnableExtensions
title OSS-Inky v4.1 Server - Inkling-2-Mini NVFP4+MXFP8 (127.0.0.1:8001)

rem Portable repo root (works from any directory after cloning)
set "OSSINKY_HOME=%~dp0"
if "%OSSINKY_HOME:~-1%"=="\" set "OSSINKY_HOME=%OSSINKY_HOME:~0,-1%"
if "%OSSINKY_MODEL_DIR%"=="" set "OSSINKY_MODEL_DIR=%OSSINKY_HOME%\hf_model"
if "%OSSINKY_WEIGHTS_DIR%"=="" set "OSSINKY_WEIGHTS_DIR=%OSSINKY_HOME%\compressed"
set "PYTHONUTF8=1"

cd /d "%OSSINKY_HOME%"
if errorlevel 1 goto :err_dir

if "%OSSINKY_BAT_DRYRUN%"=="1" goto :skip_preflight
if not exist "%OSSINKY_HOME%\engine\ossinky_engine.dll" goto :err_dll
if not exist "%OSSINKY_WEIGHTS_DIR%\resident_gpu.pt" goto :err_weights
:skip_preflight

rem If user passed explicit flags on command line, run directly without menu
if not "%~1"=="" goto :run_passthrough

:menu_preset
cls
echo ======================================================================================================
echo   OSS-Inky v4.1 Local Server  -  thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8)
echo   Endpoint : http://127.0.0.1:8001/v1   (OpenAI ^& OpenCode compatible)
echo   Sampling : Official temp=1.0, top_p=1.0, top_k=0  (all 26.4B MoE weights untouched)
echo ======================================================================================================
echo.
echo   SELECT SPEED / EXPERT PRESET (GTX 1660 Ti 6 GB Real Measured Speeds):
echo.
echo   No.  Preset        Active Experts  32K (temp=1.0)         64K (temp=1.0)         Notes
echo   ---  ------------  --------------  ---------------------  ---------------------  ----------------------------------
echo   [1]  smart-exact*  ~6.4 / 8        15.1 (18.0 code)       16.7 (20.5 code)       DEFAULT: 100%% exact think + ultra
echo   [2]  smart         ~5.9 / 8        17.3 (18.6 code)       18.1 (22.0 code)       balanced think + turbo code (FAST)
echo   [3]  off           8.00 / 8        12.9 tok/s             12.8 tok/s             100%% exact Top-8 everywhere
echo   [4]  balanced      ~6.3-7.2 / 8    14.6-15.2 tok/s        13.0 tok/s             Static KL 0.0020 (min 5 + heavy)
echo   [5]  fast          ~5.8-6.8 / 8    15.9-16.0 tok/s        14.4 tok/s             Static KL 0.0020 (min 4 + heavy)
echo   [6]  turbo         ~4.7-6.2 / 8    18.0 tok/s             17.6 tok/s             Static KL 0.0038 (min 3 + hits)
echo   [7]  ultra         ~4.8-5.9 / 8    18.8 tok/s             17.5 tok/s             Static KL 0.0058 (min 2 + hits)
echo   [8]  greedy        ~4.8-5.9 / 8    13.5+ tok/s (DS+PLD)   16.4 tok/s             Deterministic temp=0.0 + ultra
echo.
echo   Note: smart / smart-exact always use 100%% exact Top-8 on prompt prefill, then shift gears
echo         automatically between ^<^|thought^|^> reasoning and code/tool output (0.1 us switch)!
echo.

set "CHOICE="
set /p "CHOICE=Choose preset [1-8] (Enter = 1 smart-exact): "
if "%CHOICE%"=="" set "CHOICE=1"

set "TEMP_FLAGS=--temp 1.0 --top-p 1.0 --top-k 0"

if "%CHOICE%"=="1" goto :p1
if "%CHOICE%"=="2" goto :p2
if "%CHOICE%"=="3" goto :p3
if "%CHOICE%"=="4" goto :p4
if "%CHOICE%"=="5" goto :p5
if "%CHOICE%"=="6" goto :p6
if "%CHOICE%"=="7" goto :p7
if "%CHOICE%"=="8" goto :p8

echo [Invalid choice "%CHOICE%" - please enter 1 through 8]
timeout /t 2 >nul
goto :menu_preset

:p1
set "PRESET_NAME=smart-exact (100%% Exact Think + Ultra Code)"
set "PRESET_FLAGS=--smart-exact"
set "EXPERT_REF=~6.4 / 8 (8/8 prefill + 8/8 think, ultra code)"
set "SPEED_REF=32K: 15.1 (18.0 code) / 64K: 16.7 (20.5 code) tok/s"
goto :menu_ctx

:p2
set "PRESET_NAME=smart (Balanced Think + Turbo Code)"
set "PRESET_FLAGS=--smart"
set "EXPERT_REF=~5.9 / 8 (8/8 prefill + balanced think, turbo code)"
set "SPEED_REF=32K: 17.3 (18.6 code) / 64K: 18.1 (22.0 code) tok/s"
goto :menu_ctx

:p3
set "PRESET_NAME=off (100%% Exact Top-8 Lossless)"
set "PRESET_FLAGS=--moe-prune off"
set "EXPERT_REF=8.00 / 8 (KL 0.0000)"
set "SPEED_REF=32K: 12.9 tok/s / 64K: 12.8 tok/s"
goto :menu_ctx

:p4
set "PRESET_NAME=balanced (Static)"
set "PRESET_FLAGS=--moe-prune balanced"
set "EXPERT_REF=~6.3-7.2 / 8 (KL 0.0020)"
set "SPEED_REF=32K: 14.6-15.2 tok/s / 64K: 13.0 tok/s"
goto :menu_ctx

:p5
set "PRESET_NAME=fast (Static)"
set "PRESET_FLAGS=--moe-prune fast"
set "EXPERT_REF=~5.8-6.8 / 8 (KL 0.0020)"
set "SPEED_REF=32K: 15.9-16.0 tok/s / 64K: 14.4 tok/s"
goto :menu_ctx

:p6
set "PRESET_NAME=turbo (Static)"
set "PRESET_FLAGS=--turbo"
set "EXPERT_REF=~4.7-6.2 / 8 (KL 0.0038)"
set "SPEED_REF=32K: 18.0 tok/s / 64K: 17.6 tok/s"
goto :menu_ctx

:p7
set "PRESET_NAME=ultra (Static Max Speed)"
set "PRESET_FLAGS=--moe-prune ultra"
set "EXPERT_REF=~4.8-5.9 / 8 (KL 0.0058)"
set "SPEED_REF=32K: 18.8 tok/s / 64K: 17.5 tok/s"
goto :menu_ctx

:p8
set "PRESET_NAME=greedy + ultra (temp=0.0, DSpark+PLD)"
set "PRESET_FLAGS=--moe-prune ultra"
set "TEMP_FLAGS=--temp 0.0 --top-p 1.0 --top-k 0"
set "EXPERT_REF=~4.8-5.9 / 8 (Deterministic)"
set "SPEED_REF=32K: 13.5+ tok/s / 64K: 16.4 tok/s"
goto :menu_ctx

:menu_ctx
echo.
echo   SELECT CONTEXT WINDOW:
echo     [1] 32K  (32,768 tokens  -  370 NVFP4 / 56 MXFP8 VRAM slots  -  More cached experts, default)
echo     [2] 64K  (65,536 tokens  -  208 NVFP4 / 32 MXFP8 VRAM slots  -  Full 64K context)
echo.
set "CTX_CHOICE="
set /p "CTX_CHOICE=Choose context [1-2] (Enter = 1 for 32K): "
if "%CTX_CHOICE%"=="" set "CTX_CHOICE=1"

if "%CTX_CHOICE%"=="2" goto :ctx_64k
set "CTX_VAL=32768"
set "CTX_LABEL=32K (32,768 tokens, 370/56 VRAM slots)"
goto :launch

:ctx_64k
set "CTX_VAL=65536"
set "CTX_LABEL=64K (65,536 tokens, 208/32 VRAM slots)"
goto :launch

:launch
title OSS-Inky v4.1 [%PRESET_NAME% - %CTX_VAL%] (127.0.0.1:8001)

echo.
echo ======================================================================================================
echo   LAUNCHING OSS-Inky v4.1
echo   Preset   : %PRESET_NAME%
echo   Experts  : %EXPERT_REF%
echo   Speed    : %SPEED_REF%
echo   Context  : %CTX_LABEL%
echo   Sampling : %TEMP_FLAGS%
echo   Endpoint : http://127.0.0.1:8001/v1
echo   OpenCode : Run "opencode" and select "Inkling-2-Mini (OSS-Inky Native NVFP4+MXFP8)"
echo ======================================================================================================
echo.

if "%OSSINKY_BAT_DRYRUN%"=="1" goto :dryrun_menu

python -m ossinky.server --host 127.0.0.1 --port 8001 --ctx %CTX_VAL% %TEMP_FLAGS% %PRESET_FLAGS%

echo.
echo [OSS-Inky stopped - exit code %ERRORLEVEL%]
pause
exit /b %ERRORLEVEL%

:dryrun_menu
echo [DRYRUN] python -m ossinky.server --host 127.0.0.1 --port 8001 --ctx %CTX_VAL% %TEMP_FLAGS% %PRESET_FLAGS%
exit /b 0

:run_passthrough
echo ======================================================================================================
echo   OSS-Inky v4.1 Local Server (Custom CLI Flags)
echo   Endpoint : http://127.0.0.1:8001/v1
echo   Flags    : %*
echo ======================================================================================================
echo.
if "%OSSINKY_BAT_DRYRUN%"=="1" goto :dryrun_pass
python -m ossinky.server --host 127.0.0.1 --port 8001 %*
echo.
echo [OSS-Inky stopped - exit code %ERRORLEVEL%]
pause
exit /b %ERRORLEVEL%

:dryrun_pass
echo [DRYRUN] python -m ossinky.server --host 127.0.0.1 --port 8001 %*
exit /b 0

:err_dll
echo [ERROR] Native CUDA engine not built yet: %OSSINKY_HOME%\engine\ossinky_engine.dll
echo         Build it first:
echo           powershell -ExecutionPolicy Bypass -File engine\build_windows.ps1 -Arch sm_75
pause
exit /b 1

:err_weights
echo [ERROR] Packed weights not found: %OSSINKY_WEIGHTS_DIR%\resident_gpu.pt
echo         Download and pack Inkling-2-Mini first:
echo           python scripts\prepare_weights.py --download
pause
exit /b 1

:err_dir
echo [ERROR] Folder not found: %OSSINKY_HOME%
pause
exit /b 1
