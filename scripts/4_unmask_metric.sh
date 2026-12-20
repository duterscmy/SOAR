#!/usr/bin/env bash
# Other unmask metrics on Dream-7B-Base, HumanEval (Table 2): top-1/top-2
# margin (tau = 0.9) and negative entropy (tau = -0.1).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

for metric in margin neg_entropy; do
  if [[ "${metric}" == margin ]]; then tau=0.9; else tau=-0.1; fi
  for length in ${LENGTHS:-256 512}; do
    for method in greedy soar; do
      run_eval "unmask_metric/${metric}" dream humaneval "${length}" "${method}" "method=${method},metric=${metric},threshold=${tau}"
    done
  done
done
finish unmask_metric/margin
finish unmask_metric/neg_entropy
