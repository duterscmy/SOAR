#!/usr/bin/env bash
# Beam size K of SOAR on Dream-7B-Base, HumanEval, length 256 (Figure 5).
# K = 1 is confidence-based parallel decoding without search.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run_eval beam_size dream humaneval 256 greedy "method=greedy"
for k in ${BEAM_SIZES:-1 2 3 4}; do
  run_eval beam_size dream humaneval 256 "soar_beam${k}" "method=soar,beam_size=${k}"
done
finish beam_size
