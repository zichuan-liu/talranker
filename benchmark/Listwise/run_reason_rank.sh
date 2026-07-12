#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# Example:
# DATASETS="economics biology" RETRIEVAL_RESULTS_NAME="bm25_top100.txt" \
# MODEL_PATH="path/to/reasonrank-model" bash run_reason_rank.sh

DATASETS="${DATASETS:-economics}"
MODEL_PATH="${MODEL_PATH:-reasonrank-7B}"
LORA_PATH="${LORA_PATH:-}"
RETRIEVAL_RESULTS_NAME="${RETRIEVAL_RESULTS_NAME:-bm25_top100.txt}"
WINDOW_SIZE="${WINDOW_SIZE:-20}"
STEP_SIZE="${STEP_SIZE:-10}"
RETRIEVAL_NUM="${RETRIEVAL_NUM:-100}"
NUM_PASSES="${NUM_PASSES:-1}"
REASONING_MAXLEN="${REASONING_MAXLEN:-3072}"
CONTEXT_SIZE="${CONTEXT_SIZE:-32768}"
BATCH_SIZE="${BATCH_SIZE:-256}"
NUM_GPUS="${NUM_GPUS:-1}"
OUTPUT="${OUTPUT:-reason-rank.txt}"
NOTES="${NOTES:-reason-rank (cot)}"

read -r -a DATASET_ARR <<< "${DATASETS}"

CMD=(
  python run_rank_llm.py
  --model_path "${MODEL_PATH}"
  --retrieval_results_name "${RETRIEVAL_RESULTS_NAME}"
  --window_size "${WINDOW_SIZE}"
  --step_size "${STEP_SIZE}"
  --retrieval_num "${RETRIEVAL_NUM}"
  --num_passes "${NUM_PASSES}"
  --reasoning_maxlen "${REASONING_MAXLEN}"
  --datasets "${DATASET_ARR[@]}"
  --shuffle_candidates False
  --prompt_mode rank_GPT_reasoning
  --context_size "${CONTEXT_SIZE}"
  --vllm_batched True
  --batch_size "${BATCH_SIZE}"
  --output "${OUTPUT}"
  --num_gpus "${NUM_GPUS}"
  --notes "${NOTES}"
)

if [[ -n "${LORA_PATH}" ]]; then
  CMD+=(--lora_path "${LORA_PATH}")
fi

echo "Running Reason-Rank (CoT):"
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"
