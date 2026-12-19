#!/usr/bin/env bash
# Main results (Table 1, Figure 3): five decoding methods on LLaDA-8B-Base and
# Dream-7B-Base; HumanEval, MBPP and GSM8K at generation length 256 and 512.
#
#   bash scripts/1_main.sh            # both models
#   bash scripts/1_main.sh dream      # or: llada
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for model in ${*:-llada dream}; do
  for length in ${LENGTHS:-256 512}; do
    for bench in ${BENCHMARKS:-humaneval mbpp gsm8k}; do
      for method in ${METHODS:-greedy adaptive_parallel pbs pbs_parallel soar}; do
        run_eval main "${model}" "${bench}" "${length}" "${method}" "method=${method}"
      done
    done
  done
done
finish main
