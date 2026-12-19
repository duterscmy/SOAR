#!/usr/bin/env bash
# Every experiment, one after the other. Finished runs are skipped.
cd "$(dirname "${BASH_SOURCE[0]}")"
status=0
for script in 1_main 2_threshold 3_beam_size 4_unmask_metric 5_llada_instruct 6_block_diffusion; do
  bash "${script}.sh" || status=1
done
exit "${status}"
