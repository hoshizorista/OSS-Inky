#!/usr/bin/env bash
set -euo pipefail

OSSINKY_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OSSINKY_HOME
export OSSINKY_MODEL_DIR="${OSSINKY_MODEL_DIR:-${OSSINKY_HOME}/hf_model}"
export OSSINKY_WEIGHTS_DIR="${OSSINKY_WEIGHTS_DIR:-${OSSINKY_HOME}/compressed}"
export PYTHONUTF8=1

cd "${OSSINKY_HOME}"

if [[ "${OSSINKY_SH_DRYRUN:-0}" != "1" ]]; then
  if [[ ! -f "${OSSINKY_HOME}/engine/libossinky_engine.so" ]]; then
    echo "[ERROR] Native CUDA engine not built yet: ${OSSINKY_HOME}/engine/libossinky_engine.so"
    echo "        Build it first:  bash engine/build_linux.sh sm_75"
    exit 1
  fi
  if [[ ! -f "${OSSINKY_WEIGHTS_DIR}/resident_gpu.pt" ]]; then
    echo "[ERROR] Packed weights not found: ${OSSINKY_WEIGHTS_DIR}/resident_gpu.pt"
    echo "        Download and pack first:  python3 scripts/prepare_weights.py --download"
    exit 1
  fi
fi

# Direct CLI passthrough if user supplied flags
if [[ $# -gt 0 ]]; then
  echo "======================================================================================================"
  echo "  OSS-Inky v5 Local Server (Custom CLI Flags)"
  echo "  Endpoint : http://127.0.0.1:8001/v1"
  echo "  Flags    : $*"
  echo "======================================================================================================"
  if [[ "${OSSINKY_SH_DRYRUN:-0}" == "1" ]]; then
    echo "[DRYRUN] python3 -m ossinky.server --host 127.0.0.1 --port 8001 $*"
    exit 0
  fi
  exec python3 -m ossinky.server --host 127.0.0.1 --port 8001 "$@"
fi

echo "======================================================================================================"
echo "  OSS-Inky v5 Local Server  -  thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8)"
echo "  Endpoint : http://127.0.0.1:8001/v1   (OpenAI & OpenCode compatible)"
echo "  Prefill  : 60-81 tok/s exact B=256 (3.86x faster) + live progress bar"
echo "  Sampling : Official temp=1.0, top_p=1.0, top_k=0  (all 26.4B MoE weights untouched)"
echo "======================================================================================================"
echo ""
echo "  SELECT SPEED / EXPERT PRESET (GTX 1660 Ti 6 GB Real Measured v5 Speeds):"
echo ""
echo "  No.  Preset        Active Experts  64K @4.6K / @16K ctx   Code / Live OpenCode   Notes"
echo "  ---  ------------  --------------  ---------------------  ---------------------  ----------------------------------"
echo "  [1]  smart-exact*  ~6.5 / 8        12.3 think / 24.1 out  22.5 tok/s Turn 1      DEFAULT: 512t exact think + ultra"
echo "  [2]  smart         ~5.6 / 8        15.2 think / 21.0 out  18.1 avg (EXEC=PASS)   balanced think + turbo code (FAST)"
echo "  [3]  off           8.00 / 8        11.2 /  8.9 tok/s      100% exact Top-8       100% lossless everywhere"
echo "  [4]  balanced      ~5.3-6.3 / 8    14.7 / 11.4 tok/s      KL 0.0020              Static (min 5 + heavy)"
echo "  [5]  fast          ~5.0-5.8 / 8    15.9+ tok/s            KL 0.0020              Static (min 4 + heavy)"
echo "  [6]  turbo         ~3.6-5.0 / 8    17.4 / 14.2 tok/s      KL 0.0038              Static (min 3 + VRAM hits)"
echo "  [7]  ultra         ~3.1-4.8 / 8    18.0 / 15.3 tok/s      KL 0.0058              Static max speed (min 2 + hits)"
echo "  [8]  greedy        ~3.1-4.8 / 8    16.4+ tok/s (DS+PLD)   Deterministic          temp=0.0 + ultra"
echo ""
echo "  Note: smart-exact uses 100% exact Top-8 on prefill (60-81 tok/s) and first 512 <|thought|> tokens,"
echo "        auto-gears to balanced past 512t for long OpenCode plans, and shifts to ultra for code/tools!"
echo ""

read -r -p "Choose preset [1-8] (Enter = 1 smart-exact): " CHOICE
CHOICE="${CHOICE:-1}"

TEMP_FLAGS=(--temp 1.0 --top-p 1.0 --top-k 0)
case "${CHOICE}" in
  1) PRESET_NAME="smart-exact (512t Exact Think + Auto-Gear -> Ultra Code)"; PRESET_FLAGS=(--smart-exact) ;;
  2) PRESET_NAME="smart (Balanced Think -> Turbo Code)"; PRESET_FLAGS=(--smart) ;;
  3) PRESET_NAME="off (100% Exact Top-8 Lossless)"; PRESET_FLAGS=(--moe-prune off) ;;
  4) PRESET_NAME="balanced (Static)"; PRESET_FLAGS=(--moe-prune balanced) ;;
  5) PRESET_NAME="fast (Static)"; PRESET_FLAGS=(--moe-prune fast) ;;
  6) PRESET_NAME="turbo (Static)"; PRESET_FLAGS=(--turbo) ;;
  7) PRESET_NAME="ultra (Static Max Speed)"; PRESET_FLAGS=(--moe-prune ultra) ;;
  8) PRESET_NAME="greedy + ultra (temp=0.0, DSpark+PLD)"; PRESET_FLAGS=(--moe-prune ultra); TEMP_FLAGS=(--temp 0.0 --top-p 1.0 --top-k 0) ;;
  *) echo "[Invalid choice '${CHOICE}']"; exit 1 ;;
esac

echo ""
echo "  SELECT CONTEXT WINDOW (v5 Hybrid K_pc32 + V_pc32 KV):"
echo "    [1] 32K  (32,768 tokens  -  370+ NVFP4 / 56+ MXFP8 VRAM slots  -  default)"
echo "    [2] 64K  (65,536 tokens  -  257  NVFP4 / 39  MXFP8 VRAM slots  -  Full 64K context in 4.68 GB VRAM)"
echo ""
read -r -p "Choose context [1-2] (Enter = 1 for 32K): " CTX_CHOICE
CTX_CHOICE="${CTX_CHOICE:-1}"
if [[ "${CTX_CHOICE}" == "2" ]]; then
  CTX_VAL=65536
else
  CTX_VAL=32768
fi

echo ""
echo "Launching OSS-Inky v5 [${PRESET_NAME} | ctx=${CTX_VAL}] on http://127.0.0.1:8001/v1 ..."
if [[ "${OSSINKY_SH_DRYRUN:-0}" == "1" ]]; then
  echo "[DRYRUN] python3 -m ossinky.server --host 127.0.0.1 --port 8001 --ctx ${CTX_VAL} ${TEMP_FLAGS[*]} ${PRESET_FLAGS[*]}"
  exit 0
fi

exec python3 -m ossinky.server --host 127.0.0.1 --port 8001 --ctx "${CTX_VAL}" "${TEMP_FLAGS[@]}" "${PRESET_FLAGS[@]}"
