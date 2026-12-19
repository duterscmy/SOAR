#!/usr/bin/env bash
# Block diffusion on LLaDA-8B-Instruct: 256 tokens in 8 blocks of 32, on GSM8K,
# MATH500 and HumanEval (zero-shot). Not in the SOAR paper; this is the setting
# of TC-APD (https://github.com/duterscmy/TC-APD), so results can be compared:
# no chat template, tau = 0.90, up to 100 tokens per parallel step.
# TC-APD's "NFE" counts forward passes: compare it with the Steps row here, and
# its speedup with 256 / Steps.
#
#   bash scripts/6_block_diffusion.sh
#   THRESHOLD=0.95 bash scripts/6_block_diffusion.sh    # another tau
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

THRESHOLD="${THRESHOLD:-0.90}"
MAX_PARALLEL="${MAX_PARALLEL:-100}"

for length in ${LENGTHS:-256}; do
  for bench in ${BENCHMARKS:-gsm8k math500 humaneval}; do
    for method in ${METHODS:-greedy adaptive_parallel pbs soar}; do
      case "${method}" in
        soar|adaptive_parallel)
          run_eval block_diffusion llada_block "${bench}" "${length}" "${method}_tau${THRESHOLD}" \
            "method=${method},threshold=${THRESHOLD},max_parallel_tokens=${MAX_PARALLEL}" ;;
        *)
          run_eval block_diffusion llada_block "${bench}" "${length}" "${method}" "method=${method}" ;;
      esac
    done
  done
done
finish block_diffusion
