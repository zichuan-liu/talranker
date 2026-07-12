#!/bin/bash
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false

# =====================================================================
# Pipeline: 自动化评估 BEIR / BRIGHT / DL Benchmark 脚本 (Pointwise Baseline)
# =====================================================================

# 默认变量
BENCHMARK="beir"
DATASET_ARG="all"
MODEL_NAME="Lux1997/Direct-Point-4B"
MODE="non_cot"
NUM_GPUS=1

# 参数解析
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --benchmark) BENCHMARK="$2"; shift ;;
        --dataset) DATASET_ARG="$2"; shift ;;
        --model_name) MODEL_NAME="$2"; shift ;;
        --mode) MODE="$2"; shift ;;
        --num_gpus) NUM_GPUS="$2"; shift ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
    shift
done

# 支持逗号分隔的 multi-benchmark
if [[ "$BENCHMARK" == *","* ]]; then
    IFS=',' read -ra BM_ARRAY <<< "$BENCHMARK"
    echo "=========================================================="
    echo " 检测到多个 benchmarks: ${BM_ARRAY[*]}"
    echo "=========================================================="
    for BM in "${BM_ARRAY[@]}"; do
        echo ""
        echo ">>> Orchestrating pipeline for benchmark: $BM <<<"
        bash "$0" --benchmark "$BM" --dataset "$DATASET_ARG" --model_name "$MODEL_NAME" --mode "$MODE" --num_gpus "$NUM_GPUS"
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

echo "=========================================================="
echo " Starting Pointwise Baseline Pipeline"
echo " Benchmark: $BENCHMARK"
echo " Dataset(s): ${DATASETS[*]}"
echo " Model: $MODEL_NAME"
echo " Mode: $MODE"
echo " GPUs: $NUM_GPUS"
echo "=========================================================="

SAFE_MODEL="${MODEL_NAME//\//_}"
RESULTS_DIR="${SCRIPT_DIR}/results/${SAFE_MODEL}"
mkdir -p "$RESULTS_DIR"
RESULTS_SUMMARY="${RESULTS_DIR}/summary_${BENCHMARK}_${MODE}.txt"

# 检查 BEIR/BRIGHT 所需的 rank1-run-files (DL 不需要外源 TSV，它直接走 Qrels)
if [[ "$BENCHMARK" == "beir" || "$BENCHMARK" == "bright" ]]; then
    RUN_FILES_DIR="${SCRIPT_DIR}/rank1-run-files"
    if [ ! -d "$RUN_FILES_DIR" ] || [ -z "$(ls -A "$RUN_FILES_DIR" 2>/dev/null)" ]; then
        echo ">>> [预检] 未检测到 ${RUN_FILES_DIR} 数据！尝试自动下载..."
        python3 -c "
import os
from huggingface_hub import snapshot_download
os.makedirs('$RUN_FILES_DIR', exist_ok=True)
print('Downloading jhu-clsp/rank1-run-files...')
snapshot_download(repo_id='jhu-clsp/rank1-run-files', repo_type='dataset', local_dir='$RUN_FILES_DIR', local_dir_use_symlinks=False)
" || { echo "❌ 下载 rank1-run-files 失败，请手动配置。"; exit 1; }
    fi
fi

# ==========================================
# 循环执行评测
# ==========================================
for DATASET in "${DATASETS[@]}"; do
    echo "--------------------------------------------------"
    echo "-> Running Evaluation | Benchmark: $BENCHMARK | Dataset: $DATASET"
    echo "--------------------------------------------------"
    
    if [ "$BENCHMARK" == "dl" ]; then
        # 走我们新写的 Qrels Baseline 脚本
        python "${SCRIPT_DIR}/Pointwise/eval_direct_rerank.py" \
            --dataset "$DATASET" \
            --model_name "$MODEL_NAME" \
            --mode "$MODE" \
            --num_gpus "$NUM_GPUS" \
            --output_root "${SCRIPT_DIR}/results" || echo "❌ 运行 $DATASET 发生错误"
    else
        # 走原生的 MTEB 评测脚本 (BEIR/BRIGHT)
        
        # 将小写的简写映射回原始任务名
        MTEB_TASK=$DATASET
        SUBTASK="default"
        
        if [ "$BENCHMARK" == "bright" ]; then
             MTEB_TASK="BrightRetrieval"
             SUBTASK="$DATASET"
        elif [ "$BENCHMARK" == "beir" ]; then
             case "$DATASET" in
                 "trec-covid") MTEB_TASK="TRECCOVID" ;;
                 "nfcorpus") MTEB_TASK="NFCorpus" ;;
                 "fiqa") MTEB_TASK="FiQA2018" ;;
                 "arguana") MTEB_TASK="ArguAna" ;;
                 "webis-touche2020") MTEB_TASK="Touche2020" ;;
                 "dbpedia-entity") MTEB_TASK="DBPedia" ;;
                 "scidocs") MTEB_TASK="SCIDOCS" ;;
                 "climate-fever") MTEB_TASK="ClimateFEVER" ;;
                 "scifact") MTEB_TASK="SciFact" ;;
                 "nq") MTEB_TASK="NQ" ;;
                 "quora") MTEB_TASK="QuoraRetrieval" ;;
             esac
        fi
        
        # 调用原生脚本
        DATASET="$MTEB_TASK" SUBTASK="$SUBTASK" MODE="$MODE" MODEL_NAME="$MODEL_NAME" NUM_GPUS="$NUM_GPUS" OUTPUT_ROOT="${SCRIPT_DIR}/results" RUN_FILES_DIR="${SCRIPT_DIR}/rank1-run-files" bash "${SCRIPT_DIR}/Pointwise/run_pointwise.sh" || echo "❌ 运行 $DATASET 发生错误"
    fi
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
        if [ "$BENCHMARK" == "dl" ]; then
            MTEB_TASK="TRECDL2019"
            [ "$DATASET" == "dl20" ] && MTEB_TASK="TRECDL2020"
            MTEB_OUT_DIR="${SCRIPT_DIR}/results/${SAFE_MODEL}/${MODE}_${DATASET}_qrels"
        else
            # Re-calculate mappings for report discovery
            MTEB_TASK=$DATASET
            SUBTASK="default"
            if [ "$BENCHMARK" == "bright" ]; then
                 MTEB_TASK="BrightRetrieval"
                 SUBTASK="$DATASET"
            elif [ "$BENCHMARK" == "beir" ]; then
                 case "$DATASET" in
                     "trec-covid") MTEB_TASK="TRECCOVID" ;;
                     "nfcorpus") MTEB_TASK="NFCorpus" ;;
                     "fiqa") MTEB_TASK="FiQA2018" ;;
                     "arguana") MTEB_TASK="ArguAna" ;;
                     "webis-touche2020") MTEB_TASK="Touche2020" ;;
                     "dbpedia-entity") MTEB_TASK="DBPedia" ;;
                     "scidocs") MTEB_TASK="SCIDOCS" ;;
                     "climate-fever") MTEB_TASK="ClimateFEVER" ;;
                     "scifact") MTEB_TASK="SciFact" ;;
                     "nq") MTEB_TASK="NQ" ;;
                     "quora") MTEB_TASK="QuoraRetrieval" ;;
                 esac
            fi
            MTEB_OUT_DIR="${SCRIPT_DIR}/results/${SAFE_MODEL}/${MODE}_${MTEB_TASK}_${SUBTASK}"
        fi
        
        MTEB_JSON_REPORT=$(find "$MTEB_OUT_DIR" -name "${MTEB_TASK}.json" 2>/dev/null | head -n 1)
        METRICS_JSON_REPORT=$(find "$MTEB_OUT_DIR" -name "performance_metrics.json" 2>/dev/null | head -n 1)
        
        LATENCY_VAL="N/A"
        if [ -n "$METRICS_JSON_REPORT" ]; then
            LATENCY_VAL=$(python -c "
import json
try:
    d = json.load(open('$METRICS_JSON_REPORT'))
    print(f\"{d.get('avg_time_per_sample_seconds', 'N/A'):.4f}\" if isinstance(d.get('avg_time_per_sample_seconds'), float) else 'N/A')
except Exception:
    print('N/A')
")
        fi
        
        if [ -n "$MTEB_JSON_REPORT" ]; then
            # 巧妙提取 ndcg_at_10 (兼容 MTEB 各版本各种变态嵌套结构)
            NDCG_VAL=$(python -c "
import json
try:
    d = json.load(open('$MTEB_JSON_REPORT'))
    def find_ndcg(obj):
        if isinstance(obj, dict):
            if 'ndcg_at_10' in obj:
                return obj['ndcg_at_10']
            for k, v in obj.items():
                res = find_ndcg(v)
                if res is not None:
                    return res
        elif isinstance(obj, list):
            for item in obj:
                res = find_ndcg(item)
                if res is not None:
                    return res
        return None
    
    val = find_ndcg(d)
    print(val if val is not None else '')
except Exception:
    print('')
")
            
            # Count total samples processed from metrics if available
            TOTAL_SAMPLES="0"
            if [ -n "$METRICS_JSON_REPORT" ]; then
                TOTAL_SAMPLES=$(python -c "import json; print(json.load(open('$METRICS_JSON_REPORT')).get('total_samples', 0))" 2>/dev/null || echo "0")
            fi
            
            echo -e "${DATASET}\t${NDCG_VAL}\t${LATENCY_VAL}\t0/${TOTAL_SAMPLES}" >> "$RESULTS_SUMMARY"
            
            if [[ ! -z "$NDCG_VAL" ]]; then
                TOTAL_NDCG=$(awk "BEGIN {print $TOTAL_NDCG + $NDCG_VAL}")
                ((COUNT++))
            fi
        else
            echo -e "${DATASET}\tMissing\t${LATENCY_VAL}\tN/A" >> "$RESULTS_SUMMARY"
        fi
    done

    if [ "$COUNT" -gt 0 ]; then
        AVG_NDCG=$(awk "BEGIN {print $TOTAL_NDCG / $COUNT}")
        echo "--------------------------------------------------------" >> "$RESULTS_SUMMARY"
        echo -e "Average\t${AVG_NDCG}\t" >> "$RESULTS_SUMMARY"
        echo ""
        echo "=== MTEB Average nDCG@10 across $COUNT subsets: $AVG_NDCG ==="
    fi

    echo "=========================================================="
    echo " All subsets completed!"
    echo " Summary report saved to: $RESULTS_SUMMARY"
    echo "=========================================================="
    cat "$RESULTS_SUMMARY"
fi
