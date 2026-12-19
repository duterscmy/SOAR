#!/usr/bin/env bash
# LLaDA-8B-Instruct with block length 32 and zero-shot chat prompts (not in the paper).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for length in ${LENGTHS:-256 512}; do
  for bench in ${BENCHMARKS:-humaneval mbpp gsm8k}; do
    for method in ${METHODS:-greedy soar}; do
      run_eval instruct llada_instruct "${bench}" "${length}" "${method}" "method=${method}"
    done
  done
done
finish instruct
