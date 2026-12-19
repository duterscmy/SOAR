#!/usr/bin/env bash
# Confidence threshold tau of SOAR on Dream-7B-Base (Figure 4 b, c):
# MBPP at length 256 and GSM8K at length 512.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for setting in mbpp:256 gsm8k:512; do
  bench="${setting%:*}" length="${setting#*:}"
  run_eval threshold dream "${bench}" "${length}" greedy "method=greedy"
  for tau in ${THRESHOLDS:-0.70 0.80 0.90 0.95 0.98}; do
    run_eval threshold dream "${bench}" "${length}" "soar_tau${tau}" "method=soar,threshold=${tau}"
  done
done
finish threshold
