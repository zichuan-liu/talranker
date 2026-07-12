#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Usage by env vars (override as needed):
# DATASET=BrightRetrieval SUBTASK=biology MODE=non_cot MODEL_NAME=Lux1997/Direct-Point-4B NUM_GPUS=1 \
# RUN_FILES_DIR=./rank1-run-files \
# bash run_pointwise.sh

DATASET="${DATASET:-BrightRetrieval}"
SUBTASK="${SUBTASK:-biology}"
MODE="${MODE:-non_cot}"                  # cot | non_cot
MODEL_NAME="${MODEL_NAME:-Lux1997/Direct-Point-4B}"
NUM_GPUS="${NUM_GPUS:-1}"
RUN_FILES_DIR="${RUN_FILES_DIR:-${SCRIPT_DIR}/rank1-run-files}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/results}"
SKIP_PROMPT="${SKIP_PROMPT:-0}"          # 1 => --skip_prompt
PREVIOUS_RESULTS="${PREVIOUS_RESULTS:-}" # optional explicit json path

CMD=(
  python "${SCRIPT_DIR}/run_mteb_pointwise.py"
  -d "${DATASET}"
  -s "${SUBTASK}"
  -m "${MODEL_NAME}"
  -n "${NUM_GPUS}"
  --mode "${MODE}"
  --run_files_dir "${RUN_FILES_DIR}"
  --output_root "${OUTPUT_ROOT}"
)

if [[ "${SKIP_PROMPT}" == "1" ]]; then
  CMD+=(--skip_prompt)
fi

if [[ -n "${PREVIOUS_RESULTS}" ]]; then
  CMD+=(--previous_results "${PREVIOUS_RESULTS}")
fi

echo "Running pointwise reranker:"
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"
