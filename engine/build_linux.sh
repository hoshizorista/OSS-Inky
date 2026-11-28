#!/usr/bin/env bash
set -euo pipefail

ARCH="${1:-sm_75}"
ENGINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_CU="${ENGINE_DIR}/ossinky_engine.cu"
OUT_SO="${ENGINE_DIR}/libossinky_engine.so"
PTX_REPORT="${ENGINE_DIR}/ptxas_engine_report.txt"

echo "Building OSS-Inky CUDA engine (${ARCH})..."
nvcc -O3 -arch="${ARCH}" --use_fast_math -std=c++17 --shared \
  -Xcompiler "-fPIC -O3 -mavx2 -mfma -fopenmp" \
  -Xptxas -v \
  -I"${ENGINE_DIR}" \
  -o "${OUT_SO}" "${SRC_CU}" -lcublas 2>&1 | tee "${PTX_REPORT}"

if grep -E "spill stores|spill loads" "${PTX_REPORT}" | grep -qv "0 bytes spill stores, 0 bytes spill loads"; then
  echo "[WARNING] Register spills detected in PTXAS report! Check ${PTX_REPORT}"
else
  echo "PTXAS verified: 0 register spills across all kernels!"
fi
echo "Built: ${OUT_SO}"
