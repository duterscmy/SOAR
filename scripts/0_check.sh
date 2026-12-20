#!/usr/bin/env bash
# Quick check of your setup: the first 5 GSM8K questions of 5_block_diffusion.sh,
# compared with our released outputs. Run it before the full experiments.
export LIMIT="${LIMIT:-5}" BENCHMARKS="${BENCHMARKS:-gsm8k}" LENGTHS=256 THRESHOLD=0.95
export OUT_ROOT="${OUT_ROOT:-outputs}/check_${LIMIT}"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/5_block_diffusion.sh
[[ "${DRY_RUN:-0}" == 1 ]] || "${PYTHON:-python}" tools/compare_results.py "${OUT_ROOT}/block_diffusion"
