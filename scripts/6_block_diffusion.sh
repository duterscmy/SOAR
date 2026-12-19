#!/usr/bin/env bash
# Block diffusion on LLaDA-8B-Instruct: 256 tokens in 8 blocks of 32, zero-shot,
# no chat template, tau = 0.95. GSM8K, MATH500, HumanEval and MBPP. These are the
# updated results in the README, not a table of the paper. Same model, prompts and
# lengths as TC-APD (https://github.com/duterscmy/TC-APD), which uses other taus.
# TC-APD's "NFE" counts forward passes: compare it with the Steps row here, and
# its speedup with 256 / Steps.
#
#   bash scripts/6_block_diffusion.sh
#   THRESHOLD=0.90 bash scripts/6_block_diffusion.sh    # another tau
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

THRESHOLD="${THRESHOLD:-0.95}"

for length in ${LENGTHS:-256}; do
  for bench in ${BENCHMARKS:-gsm8k math500 humaneval mbpp}; do
    for method in ${METHODS:-greedy adaptive_parallel soar}; do
      case "${method}" in
        soar|adaptive_parallel)
          run_eval block_diffusion llada_block "${bench}" "${length}" "${method}_tau${THRESHOLD}" \
            "method=${method},threshold=${THRESHOLD}" ;;
        *)
          run_eval block_diffusion llada_block "${bench}" "${length}" "${method}" "method=${method}" ;;
      esac
    done
  done
done
finish block_diffusion
