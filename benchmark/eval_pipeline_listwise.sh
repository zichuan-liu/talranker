#!/bin/bash
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false

# =====================================================================
# Pipeline: 自动化评估 BEIR / BRIGHT / DL Benchmark 脚本 (Listwise Baseline)
# =====================================================================

# 默认变量
BENCHMARK="beir"
DATASET_ARG="all"
MODEL_NAME="Qwen/Qwen3-4B"
MODE="non_cot"
NUM_GPUS=1
BATCH_SIZE=256

# 参数解析
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --benchmark) BENCHMARK="$2"; shift ;;
        --dataset) DATASET_ARG="$2"; shift ;;
        --model_name) MODEL_NAME="$2"; shift ;;
        --mode) MODE="$2"; shift ;;
        --num_gpus) NUM_GPUS="$2"; shift ;;
        --batch_size) BATCH_SIZE="$2"; shift ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

# 支持逗号分隔的 multi-benchmark
if [[ "$BENCHMARK" == *","* ]]; then
    IFS="," read -ra BM_ARRAY <<< "$BENCHMARK"
    echo "=========================================================="
    echo " 检测到多个 benchmarks: ${BM_ARRAY[*]}"
    echo "=========================================================="
    for BM in "${BM_ARRAY[@]}"; do
        echo ""
        echo ">>> Orchestrating pipeline for benchmark: $BM <<<"
        bash "$0" --benchmark "$BM" --dataset "$DATASET_ARG" --model_name "$MODEL_NAME" --mode "$MODE" --num_gpus "$NUM_GPUS" --batch_size "$BATCH_SIZE"
    done
    exit 0
fi

# 确定要运行的数据集列表
if [ "$DATASET_ARG" == "all" ]; then
    if [ "$BENCHMARK" == "dl" ]; then
        DATASETS=("dl19" "dl20")
    elif [ "$BENCHMARK" == "bright" ]; then
        DATASETS=("biology" "earth_science" "economics" "psychology" "robotics" "stackoverflow" "sustainable_living" "pony" "leetcode" "aops" "theoremqa_theorems" "theoremqa_questions")
    elif [ "$BENCHMARK" == "beir" ]; then
        # The 9 core BEIR datasets requested
        DATASETS=("arguana" "climate-fever" "dbpedia-entity" "fiqa" "nfcorpus" "scidocs" "scifact" "webis-touche2020" "trec-covid")
    else
        echo "Error: 未知 benchmark $BENCHMARK"
        exit 1
    fi
else
    DATASETS=("$DATASET_ARG")
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
SCRIPT_DIR=$(pwd)
LISTWISE_DIR="${SCRIPT_DIR}/Listwise"

echo "=========================================================="
echo " Starting Listwise Baseline Pipeline"
echo " Benchmark: $BENCHMARK"
echo " Dataset(s): ${DATASETS[*]}"
echo " Model: $MODEL_NAME"
echo " Mode: $MODE"
echo " GPUs: $NUM_GPUS"
echo " Batch Size: $BATCH_SIZE"
echo "=========================================================="

SAFE_MODEL="${MODEL_NAME//\//_}"
RESULTS_DIR="${SCRIPT_DIR}/results_listwise/${SAFE_MODEL}"
mkdir -p "$RESULTS_DIR"
RESULTS_SUMMARY="${RESULTS_DIR}/summary_${BENCHMARK}_${MODE}.txt"

# 切换到 Listwise 目录执行
cd "$LISTWISE_DIR"

# ==========================================
# 循环执行评测
# ==========================================
for DATASET in "${DATASETS[@]}"; do
    echo "--------------------------------------------------"
    echo "-> Running Evaluation | Benchmark: $BENCHMARK | Dataset: $DATASET"
    echo "--------------------------------------------------"
    
    NOTES="listwise_eval_${MODE}"
    
    # 调用底层脚本
    DATASETS="$DATASET" \
    MODEL_PATH="$MODEL_NAME" \
    NUM_GPUS="$NUM_GPUS" \
    BATCH_SIZE="$BATCH_SIZE" \
    OUTPUT="listwise-rank-${MODE}.txt" \
    NOTES="$NOTES" \
    bash run_direct_rank.sh || echo "❌ 运行 $DATASET 发生错误"
    
done

# ==========================================
# [Step 5] Generating Summary Report
# ==========================================
echo ""
echo "=========================================================="
echo " [Step 5] Generating Summary Report"
echo "=========================================================="

if [ "$DATASET_ARG" == "all" ] || [ ${#DATASETS[@]} -gt 0 ]; then
    TOTAL_NDCG=0
    COUNT=0

    echo -e "Dataset\tnDCG@10\tAvgLatency(s)\tHops/Total" > "$RESULTS_SUMMARY"
    echo "--------------------------------------------------------" >> "$RESULTS_SUMMARY"

    for DATASET in "${DATASETS[@]}"; do
        RESULT_JSON="${LISTWISE_DIR}/results/${DATASET}.json"
        
        LATENCY_VAL="N/A"
        NDCG_VAL="Missing"
        
        if [ -f "$RESULT_JSON" ]; then
            # 解析 json (它是一个 list, 取最新的一个字典)
            METRICS=$(python3 -c "
import json
try:
    with open(\"$RESULT_JSON\", \"r\") as f:
        data = json.load(f)
    if isinstance(data, list) and len(data) > 0:
        d = data[-1]
        time_cost = float(d.get(\"time_cost\", 0))
        ndcg_10 = d.get(\"NDCG@10\", \"Missing\")
        if ndcg_10 != \"Missing\":
            # convert 75.11 to 0.7511 format for consistency
            try:
                ndcg_10 = f\"{float(ndcg_10)/100.0:.4f}\"
            except:
                pass
        print(f\"{time_cost:.4f} {ndcg_10}\")
except Exception as e:
    print(\"N/A Missing\")
")
            read -r LATENCY_VAL NDCG_VAL <<< "$METRICS"
            
            # Since Listwise processes queries, total samples usually = number of queries.
            # We will just put "0/N/A" since listwise doesnt use tool hops.
            echo -e "${DATASET}\t${NDCG_VAL}\t${LATENCY_VAL}\t0/N/A" >> "$RESULTS_SUMMARY"
            
            if [[ "$NDCG_VAL" != "Missing" && "$NDCG_VAL" != "" && "$NDCG_VAL" != "N/A" ]]; then
                TOTAL_NDCG=$(awk "BEGIN {print $TOTAL_NDCG + $NDCG_VAL}")
                ((COUNT++))
            fi
        else
            echo -e "${DATASET}\tMissing\tN/A\tN/A" >> "$RESULTS_SUMMARY"
        fi
    done

    if [ "$COUNT" -gt 0 ]; then
        AVG_NDCG=$(awk "BEGIN {print $TOTAL_NDCG / $COUNT}")
        echo "--------------------------------------------------------" >> "$RESULTS_SUMMARY"
        echo -e "Average\t${AVG_NDCG}\t" >> "$RESULTS_SUMMARY"
        echo ""
        echo "=== Average nDCG@10 across $COUNT subsets: $AVG_NDCG ==="
    fi

    echo "=========================================================="
    echo " All subsets completed!"
    echo " Summary report saved to: $RESULTS_SUMMARY"
    echo "=========================================================="
    cat "$RESULTS_SUMMARY"
fi
