#!/usr/bin/env bash
# Shared settings and helpers for scripts/[1-6]_*.sh. Source, don't run.
#
# All optional:
#   LLADA_PATH, DREAM_PATH, LLADA_INSTRUCT_PATH
#                model name or local directory        (default: Hugging Face Hub)
#   OUT_ROOT     where logs and results go           (default: outputs)
#   LENGTHS      generation lengths                  (default: per script)
#   BENCHMARKS   benchmarks to run                   (default: per script)
#   METHODS      decoding methods                    (default: per script)
#   LIMIT        only the first N examples (smoke test)
#   DRY_RUN=1    print the commands instead of running them
#   LAUNCHER     default "accelerate launch --num_processes 1"; use
#                "--num_processes 4" for 4 GPUs, or "python" for a plain run
#   PYTHON       interpreter for CPU-side tools      (default: python)
#
# Each run writes ${OUT_ROOT}/<experiment>/<model>/<benchmark>_<length>/<run>/.
# Finished runs are skipped, so a script can be restarted after an interruption.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

LLADA_PATH="${LLADA_PATH:-GSAI-ML/LLaDA-8B-Base}"
LLADA_INSTRUCT_PATH="${LLADA_INSTRUCT_PATH:-GSAI-ML/LLaDA-8B-Instruct}"
DREAM_PATH="${DREAM_PATH:-Dream-org/Dream-v0-Base-7B}"
OUT_ROOT="${OUT_ROOT:-outputs}"
LAUNCHER="${LAUNCHER:-accelerate launch --num_processes 1}"
PYTHON="${PYTHON:-python}"

export HF_ALLOW_CODE_EVAL=1                 # HumanEval / MBPP execute generated code
export HF_DATASETS_TRUST_REMOTE_CODE=true
export TOKENIZERS_PARALLELISM=false
FAILED=0

model_args() {   # <model> -> lm-eval --model and the pretrained path
  case "$1" in
    llada)          echo "soar_llada pretrained=${LLADA_PATH}" ;;
    llada_instruct) echo "soar_llada pretrained=${LLADA_INSTRUCT_PATH},chat=true,block_length=32" ;;
    llada_block)    echo "soar_llada pretrained=${LLADA_INSTRUCT_PATH},chat=false,block_length=${BLOCK_LENGTH:-32}" ;;
    dream)          echo "soar_dream pretrained=${DREAM_PATH}" ;;
    *) echo "Unknown model '$1'" >&2; return 1 ;;
  esac
}

task_args() {    # <model> <benchmark> -> task and number of few-shot examples
  case "$1/$2" in
    */humaneval)          echo "--tasks humaneval --num_fewshot 0" ;;
    llada_instruct/mbpp|llada_block/mbpp) echo "--tasks mbpp --num_fewshot 0" ;;
    */mbpp)               echo "--tasks mbpp --num_fewshot 3" ;;
    llada_instruct/gsm8k|llada_block/gsm8k) echo "--tasks gsm8k_cot_zeroshot --num_fewshot 0" ;;
    llada_block/math500)  echo "--tasks minerva_math500 --num_fewshot 0 --include_path tasks" ;;
    llada/gsm8k)          echo "--tasks gsm8k --num_fewshot 4" ;;
    dream/gsm8k)          echo "--tasks gsm8k_cot --num_fewshot 4" ;;
    *) echo "Unknown benchmark '$2'" >&2; return 1 ;;
  esac
}

# run_eval <experiment> <model> <benchmark> <length> <run name> <decoding args>
run_eval() {
  local experiment="$1" model="$2" bench="$3" length="$4" run="$5" decoding="$6"
  local run_dir="${OUT_ROOT}/${experiment}/${model}/${bench}_${length}/${run}"
  local model_name pretrained tasks
  read -r model_name pretrained <<< "$(model_args "${model}")"
  tasks="$(task_args "${model}" "${bench}")"
  local args="${pretrained},gen_length=${length},${decoding}"
  # Scored after extracting the function, see tools/rescore_code.py.
  local rescore=0
  if [[ "${model}/${bench}" == dream/humaneval ]]; then args+=",ignore_until=true"; rescore=1; fi
  if [[ "${model}/${bench}" == llada_block/mbpp ]]; then rescore=1; fi

  # shellcheck disable=SC2206  # LAUNCHER and tasks are split on purpose
  local cmd=(${LAUNCHER} eval.py --model "${model_name}" ${tasks} --model_args "${args}"
             --batch_size 1 --log_samples --confirm_run_unsafe_code --output_path "${run_dir}")
  [[ -n "${LIMIT:-}" ]] && cmd+=(--limit "${LIMIT}")

  if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
  if [[ -f "${run_dir}/done" ]]; then echo "[skip] ${run_dir}"; return 0; fi
  mkdir -p "${run_dir}"
  echo "[run]  ${run_dir}"
  # A failed run is reported and skipped so that a long batch keeps going.
  if "${cmd[@]}" > "${run_dir}/run.log" 2>&1 &&
     { [[ "${rescore}" == 0 ]] || "${PYTHON}" tools/rescore_code.py "${run_dir}" >> "${run_dir}/run.log" 2>&1; }; then
    touch "${run_dir}/done"
  else
    echo "[fail] see ${run_dir}/run.log" >&2; FAILED=1
  fi
}

finish() {       # <experiment>: print its table; non-zero exit if a run failed
  [[ "${DRY_RUN:-0}" == 1 ]] && return 0
  "${PYTHON}" tools/summarize.py "${OUT_ROOT}/$1"
  return "${FAILED}"
}
