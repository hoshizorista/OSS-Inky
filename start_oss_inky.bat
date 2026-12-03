@echo off
setlocal EnableExtensions
title OSS-Inky v5 Server - Inkling-2-Mini NVFP4+MXFP8 (127.0.0.1:8001)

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
echo   OSS-Inky v5 Local Server  -  thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8)
echo   Endpoint : http://127.0.0.1:8001/v1   (OpenAI ^& OpenCode compatible)
echo   Prefill  : 60-81 tok/s exact B=256 (3.86x faster) + live progress bar
echo   Sampling : Official temp=1.0, top_p=1.0, top_k=0  (all 26.4B MoE weights untouched)
echo ======================================================================================================
echo.
echo   SELECT SPEED / EXPERT PRESET (GTX 1660 Ti 6 GB Real Measured v5 Speeds):
echo.
echo   No.  Preset        Active Experts  64K @4.6K / @16K ctx   Code / Live OpenCode   Notes
echo   ---  ------------  --------------  ---------------------  ---------------------  ----------------------------------
echo   [1]  smart-exact*  ~6.5 / 8        12.3 think / 24.1 out  22.5 tok/s Turn 1      DEFAULT: 512t exact think + ultra
echo   [2]  smart         ~5.6 / 8        15.2 think / 21.0 out  18.1 avg (EXEC=PASS)   balanced think + turbo code (FAST)
echo   [3]  off           8.00 / 8        11.2 /  8.9 tok/s      100%% exact Top-8       100%% lossless everywhere
echo   [4]  balanced      ~5.3-6.3 / 8    14.7 / 11.4 tok/s      KL 0.0020              Static (min 5 + heavy)
echo   [5]  fast          ~5.0-5.8 / 8    15.9+ tok/s            KL 0.0020              Static (min 4 + heavy)
echo   [6]  turbo         ~3.6-5.0 / 8    17.4 / 14.2 tok/s      KL 0.0038              Static (min 3 + VRAM hits)
echo   [7]  ultra         ~3.1-4.8 / 8    18.0 / 15.3 tok/s      KL 0.0058              Static max speed (min 2 + hits)
echo   [8]  greedy        ~3.1-4.8 / 8    16.4+ tok/s (DS+PLD)   Deterministic          temp=0.0 + ultra
echo.
echo   Note: smart-exact uses 100%% exact Top-8 on prefill (60-81 tok/s) and first 512 ^<^|thought^|^> tokens,
echo         auto-gears to balanced past 512t for long OpenCode plans, and shifts to ultra for code/tools!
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
set "PRESET_NAME=smart-exact (512t Exact Think + Auto-Gear + Ultra Code)"
set "PRESET_FLAGS=--smart-exact"
set "EXPERT_REF=~6.5 / 8 (8/8 prefill + 512t exact think, balanced long-think, ultra code)"
set "SPEED_REF=Live OpenCode Turn 1: 22.5 tok/s / 64K Code: 24.1 tok/s / Prefill: 60-81 tok/s"
goto :menu_ctx

:p2
set "PRESET_NAME=smart (Balanced Think + Turbo Code)"
set "PRESET_FLAGS=--smart"
set "EXPERT_REF=~5.6 / 8 (8/8 prefill + balanced think, turbo code)"
set "SPEED_REF=64K: 18.1 tok/s avg (15.2 think, 21.0 code) / Prefill: 60-81 tok/s"
goto :menu_ctx

:p3
set "PRESET_NAME=off (100%% Exact Top-8 Lossless)"
set "PRESET_FLAGS=--moe-prune off"
set "EXPERT_REF=8.00 / 8 (KL 0.0000)"
set "SPEED_REF=64K: 11.2 tok/s @4.6K / 8.9 tok/s @16K / Prefill: 60-81 tok/s"
goto :menu_ctx

:p4
set "PRESET_NAME=balanced (Static)"
set "PRESET_FLAGS=--moe-prune balanced"
set "EXPERT_REF=~5.3-6.3 / 8 (KL 0.0020)"
set "SPEED_REF=64K: 14.7 tok/s @4.6K / 11.4 tok/s @16K"
goto :menu_ctx

:p5
set "PRESET_NAME=fast (Static)"
set "PRESET_FLAGS=--moe-prune fast"
set "EXPERT_REF=~5.0-5.8 / 8 (KL 0.0020)"
set "SPEED_REF=32K/64K: 15.9+ tok/s"
goto :menu_ctx

:p6
set "PRESET_NAME=turbo (Static)"
set "PRESET_FLAGS=--turbo"
set "EXPERT_REF=~3.6-5.0 / 8 (KL 0.0038)"
set "SPEED_REF=64K: 17.4 tok/s @4.6K / 14.2 tok/s @16K"
goto :menu_ctx

:p7
set "PRESET_NAME=ultra (Static Max Speed)"
set "PRESET_FLAGS=--moe-prune ultra"
set "EXPERT_REF=~3.1-4.8 / 8 (KL 0.0058)"
set "SPEED_REF=64K: 18.0 tok/s @4.6K / 15.3 tok/s @16K"
goto :menu_ctx

:p8
set "PRESET_NAME=greedy + ultra (temp=0.0, DSpark+PLD)"
set "PRESET_FLAGS=--moe-prune ultra"
set "TEMP_FLAGS=--temp 0.0 --top-p 1.0 --top-k 0"
set "EXPERT_REF=~3.1-4.8 / 8 (Deterministic)"
set "SPEED_REF=64K: 16.4+ tok/s (DSpark + 6-gram PLD)"
goto :menu_ctx

:menu_ctx
echo.
echo   SELECT CONTEXT WINDOW (v5 Hybrid K_pc32 + V_pc32 KV):
echo     [1] 32K  (32,768 tokens  -  370+ NVFP4 / 56+ MXFP8 VRAM slots  -  More cached experts, default)
echo     [2] 64K  (65,536 tokens  -  257  NVFP4 / 39  MXFP8 VRAM slots  -  Full 64K context in 4.68 GB VRAM)
echo.
set "CTX_CHOICE="
set /p "CTX_CHOICE=Choose context [1-2] (Enter = 1 for 32K): "
if "%CTX_CHOICE%"=="" set "CTX_CHOICE=1"

if "%CTX_CHOICE%"=="2" goto :ctx_64k
set "CTX_VAL=32768"
set "CTX_LABEL=32K (32,768 tokens, 370+/56+ VRAM slots)"
goto :launch

:ctx_64k
set "CTX_VAL=65536"
set "CTX_LABEL=64K (65,536 tokens, 257/39 VRAM slots)"
goto :launch

:launch
title OSS-Inky v5 [%PRESET_NAME% - %CTX_VAL%] (127.0.0.1:8001)

echo.
echo ======================================================================================================
echo   LAUNCHING OSS-Inky v5 ("OpenCode Speed Pack")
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
echo   OSS-Inky v5 Local Server (Custom CLI Flags)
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
