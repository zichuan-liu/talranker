#!/bin/bash

# eval_pipeline_mteb.sh
# 
# 这是一个迁移到 MTEB 自动评测体系的 Pipeline 版本。
# 使用它，你不再需要手动提供 qrels 或运行 pyserini.trec_eval，
# 而是直接使用生成的 scored_jsonl 让 MTEB 官方计算所有的标准学术指标。

# Default Variables
BENCHMARK="beir"
DATASET_ARG="all"
LORA_PATH="Qwen/Qwen3-4B"
PROMPT_FILE="_v2"
RANK_TYPE="pointwise"
MAX_LENGTH=8192
COMPLETION_LENGTH=1024
TEMPERATURE=0
FORCE_RERUN=0
START_STEP=1

# Argument Parser
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --benchmark) BENCHMARK="$2"; shift ;;
        --dataset) DATASET_ARG="$2"; shift ;;
        --lora_path) LORA_PATH="$2"; shift ;;
        --prompt_file) PROMPT_FILE="$2"; shift ;;
        --rank_type) RANK_TYPE="$2"; shift ;;
        --max_length) MAX_LENGTH="$2"; shift ;;
        --completion_length) COMPLETION_LENGTH="$2"; shift ;;
        --temperature) TEMPERATURE="$2"; shift ;;
        --rerun) FORCE_RERUN=1 ;;
        --start_step) START_STEP="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Check if BENCHMARK contains comma for multi-benchmark routing
if [[ "$BENCHMARK" == *","* ]]; then
    IFS=',' read -ra BM_ARRAY <<< "$BENCHMARK"
    echo "=========================================================="
    echo " Detected multiple benchmarks: ${BM_ARRAY[*]}"
    echo "=========================================================="
    for BM in "${BM_ARRAY[@]}"; do
        echo ""
        echo ">>> Orchestrating pipeline for benchmark: $BM <<<"
        CMD=("bash" "$0" "--benchmark" "$BM" "--dataset" "$DATASET_ARG" "--lora_path" "$LORA_PATH" "--prompt_file" "$PROMPT_FILE" "--rank_type" "$RANK_TYPE" "--max_length" "$MAX_LENGTH" "--completion_length" "$COMPLETION_LENGTH" "--temperature" "$TEMPERATURE" "--start_step" "$START_STEP")
        if [ "$FORCE_RERUN" == "1" ]; then
            CMD+=("--rerun")
        fi
        "${CMD[@]}"
    done
    exit 0
fi

echo "=========================================================="
echo " Starting MTEB-based Evaluation Pipeline"
echo " Benchmark: $BENCHMARK"
echo " Dataset(s): $DATASET_ARG"
echo " Model/LoRA: $LORA_PATH"
echo " Rank Type: $RANK_TYPE"
echo " Force Rerun: $FORCE_RERUN"
echo " Start Step: $START_STEP"
echo "=========================================================="

if [ "$DATASET_ARG" == "all" ]; then
    if [ "$BENCHMARK" == "dl" ]; then
        DATASETS=("dl19" "dl20")
    elif [ "$BENCHMARK" == "bright" ]; then
        DATASETS=("biology" "earth_science" "economics" "psychology" "robotics" "stackoverflow" "sustainable_living" "pony" "leetcode" "aops" "theoremqa_theorems" "theoremqa_questions")
    elif [ "$BENCHMARK" == "beir" ]; then
        # The 9 core BEIR datasets requested (removed quora and nq to match baseline core list)
        DATASETS=("arguana" "climate-fever" "dbpedia-entity" "fiqa" "nfcorpus" "scidocs" "scifact" "webis-touche2020" "trec-covid")
    else
        echo "Error: Unknown benchmark $BENCHMARK for 'all' dataset option."
        exit 1
    fi
else
    DATASETS=("$DATASET_ARG")
fi

SAFE_LORA_PATH=$(basename "$LORA_PATH")
RUN_OUT_DIR="results/${RANK_TYPE}/runs_${BENCHMARK}/${SAFE_LORA_PATH}/${PROMPT_FILE}"
RUN_EVAL_DATA_DIR="${RUN_OUT_DIR}/eval_data"
mkdir -p "$RUN_EVAL_DATA_DIR"
mkdir -p eval_data

RESULTS_SUMMARY="${RUN_OUT_DIR}/summary_ndcg10_mteb.txt"

echo ""
echo "=========================================================="
echo " [Step 1] Preparing Data for all subsets"
echo "=========================================================="

# MTEB 映射函数
get_mteb_params() {
    local bm=$1
    local ds=$2
    if [ "$bm" == "beir" ]; then
        case "$ds" in
            "trec-covid") echo "TRECCOVID default test" ;;
            "nfcorpus") echo "NFCorpus default test" ;;
            "fiqa") echo "FiQA2018 default test" ;;
            "arguana") echo "ArguAna default test" ;;
            "webis-touche2020") echo "Touche2020 default test" ;;
            "quora") echo "QuoraRetrieval default dev" ;;
            "dbpedia-entity") echo "DBPedia default test" ;;
            "scidocs") echo "SCIDOCS default test" ;;
            "climate-fever") echo "ClimateFEVER default test" ;;
            "scifact") echo "SciFact default test" ;;
            "nq") echo "NQ default test" ;;
            *) echo "UNKNOWN default test" ;;
        esac
    elif [ "$bm" == "bright" ]; then
        echo "BrightRetrieval $ds standard"
    elif [ "$bm" == "dl" ]; then
        case "$ds" in
            "dl19") echo "TRECDL2019 default test" ;;
            "dl20") echo "TRECDL2020 default test" ;;
            *) echo "UNKNOWN default test" ;;
        esac
    else
        echo "UNKNOWN default test"
    fi
}

echo ">>> Checking and downloading rank1-run-files if needed..."
if [ "$START_STEP" -le 1 ]; then
    python prepare_eval_data_mteb.py --mteb_task SciFact --output /dev/null --download || true
fi

MERGED_JSONL="${RUN_EVAL_DATA_DIR}/${BENCHMARK}_merged_top100.jsonl"
if [ "$START_STEP" -le 1 ]; then
    rm -f "$MERGED_JSONL"
fi

DATASETS_TO_RUN=()

for DATASET in "${DATASETS[@]}"; do
    INPUT_JSONL="eval_data/${BENCHMARK}_${DATASET}_top100.jsonl"
    MTEB_PARAMS=$(get_mteb_params "$BENCHMARK" "$DATASET")
    read -r MTEB_TASK MTEB_SUBSET MTEB_SPLIT <<< "$MTEB_PARAMS"
    
    if [ "$MTEB_TASK" == "UNKNOWN" ]; then
        echo "Warning: Dataset $DATASET in $BENCHMARK is not mapped to an MTEB task. Skipping..."
        continue
    fi
    
    MTEB_OUT_DIR="${RUN_OUT_DIR}/mteb_eval_${DATASET}"
    MTEB_JSON_REPORT="${MTEB_OUT_DIR}/${MTEB_TASK}.json"
    
    if [ -f "$MTEB_JSON_REPORT" ] && [ "$FORCE_RERUN" == "0" ]; then
        echo ">>> [Skip] Final MTEB result already exists for $DATASET in $MTEB_OUT_DIR"
        continue
    elif [ -f "$MTEB_JSON_REPORT" ] && [ "$FORCE_RERUN" == "1" ]; then
        echo ">>> [Rerun] Force rerun requested. Will overwrite existing result for $DATASET."
    fi
    
    DATASETS_TO_RUN+=("$DATASET")
    
    if [ "$START_STEP" -le 1 ]; then
        if [ ! -f "$INPUT_JSONL" ]; then
            echo ">>> Preparing BM25 top-100 candidate data via MTEB and rank1-run-files for $DATASET..."
            python prepare_eval_data_mteb.py \
                --mteb_task "$MTEB_TASK" \
                --subset "$MTEB_SUBSET" \
                --split "$MTEB_SPLIT" \
                --output "$INPUT_JSONL"
        else
            echo ">>> Cached BM25 data found at: $INPUT_JSONL"
        fi
        if [ -f "$INPUT_JSONL" ]; then
            cat "$INPUT_JSONL" >> "$MERGED_JSONL"
        fi
    fi
done

echo ""
echo "=========================================================="
echo " [Step 2] Running Labeling (Inference) on Merged Data"
echo "=========================================================="
OUTPUT_SUFFIX="scored"
SCORED_MERGED_JSONL="${MERGED_JSONL}.${OUTPUT_SUFFIX}"

if [ "$START_STEP" -le 2 ]; then
    if [ ${#DATASETS_TO_RUN[@]} -eq 0 ]; then
        echo ">>> All requested datasets have existing results. Skipping inference."
    elif [ -f "$SCORED_MERGED_JSONL" ] && [ "$FORCE_RERUN" == "0" ]; then
        echo ">>> Cached scored file found at $SCORED_MERGED_JSONL. Skipping labeling inference."
    else
        conda deactivate 2>/dev/null || true
        conda activate inference || true

        if [ "$RANK_TYPE" == "searchwise" ]; then
            echo ">>> Running Multi-Hop labeling_rerun.py for inference on $MERGED_JSONL..."
            
            MAX_HOPS=2
            for (( hop=1; hop<=MAX_HOPS; hop++ )); do
                echo ">>> [Searchwise] Executing Hop $hop / $MAX_HOPS..."
                if [ $hop -eq 1 ]; then
                    INPUT_FILE="$MERGED_JSONL"
                else
                    INPUT_FILE="$SCORED_MERGED_JSONL"
                fi
                OUTPUT_FILE="$SCORED_MERGED_JSONL"
                
                python ../labeling_rerun.py \
                    -m "$LORA_PATH" \
                    -i "$INPUT_FILE" \
                    -o "$OUTPUT_FILE" \
                    -p "../prompts/prompt_${RANK_TYPE}${PROMPT_FILE}.toml" \
                    -r "$RANK_TYPE" \
                    -bs 5000 \
                    -df "title,doc_text" \
                    -tk "$(if [ "$TEMPERATURE" != "0" ]; then echo True; else echo False; fi)" \
                    -c "$COMPLETION_LENGTH" \
                    -l "$MAX_LENGTH"
            done
        else
            echo ">>> Running Single-Hop labeling.py for inference on $MERGED_JSONL..."
            python ../labeling.py \
                -m "$LORA_PATH" \
                -e "$MERGED_JSONL" \
                -n "$OUTPUT_SUFFIX" \
                -r "$RANK_TYPE" \
                -p "$PROMPT_FILE" \
                -l "$MAX_LENGTH" \
                -c "$COMPLETION_LENGTH" \
                -t "$TEMPERATURE" \
                -d "${RUN_EVAL_DATA_DIR}/" \
                -b "doc_text" \
                -bs 5000
        fi

        if [ ! -f "$SCORED_MERGED_JSONL" ]; then
            echo "Error: Output file $SCORED_MERGED_JSONL not found. labeling inference failed. Exiting..."
            exit 1
        fi
    fi
else
    echo ">>> Skipping Step 2 as requested by --start_step=$START_STEP."
fi

echo ""
echo "=========================================================="
echo " [Step 3] Pointwise Fallback for Missing Scores"
echo "=========================================================="
if [ "$START_STEP" -le 3 ]; then
    if [ -f "$SCORED_MERGED_JSONL" ]; then
        # Use _missing.jsonl so labeling.py's splitext(".jsonl")[0] + ".jsonl.scored" works cleanly
        FALLBACK_INPUT="${SCORED_MERGED_JSONL}_missing.jsonl"
        FALLBACK_OUTPUT="${SCORED_MERGED_JSONL}_missing.jsonl.scored"
        
        # 提取缺失分数的数据
        python -c "
import json
input_file = '$SCORED_MERGED_JSONL'
fallback_input = '$FALLBACK_INPUT'
score_field = '${RANK_TYPE}_score'

missing_count = 0
with open(input_file, 'r', encoding='utf-8') as f_in, \
     open(fallback_input, 'w', encoding='utf-8') as f_out:
    for line in f_in:
        if not line.strip(): continue
        obj = json.loads(line)
        if obj.get(score_field) is None or obj.get(score_field) == -1.0:
            f_out.write(line)
            missing_count += 1
print(missing_count)
" > "${RUN_EVAL_DATA_DIR}/missing_count.txt"

        MISSING_COUNT=$(cat "${RUN_EVAL_DATA_DIR}/missing_count.txt")
        if [ "$MISSING_COUNT" -gt 0 ]; then
            echo ">>> Found $MISSING_COUNT items with missing/failed scores. Running pointwise fallback..."
            
            # 使用单跳 pointwise 兜底
            python ../labeling.py \
                -m "$LORA_PATH" \
                -e "$FALLBACK_INPUT" \
                -n "scored" \
                -r "pointwise" \
                -p "_v2" \
                -l "$MAX_LENGTH" \
                -t "$TEMPERATURE" \
                -d "${RUN_EVAL_DATA_DIR}/" \
                -b "doc_text" \
                -bs 5000
            
            if [ -f "$FALLBACK_OUTPUT" ]; then
                # 合并回原始文件
                python -c "
import json
original_file = '$SCORED_MERGED_JSONL'
fallback_file = '$FALLBACK_OUTPUT'
score_field = '${RANK_TYPE}_score'

# 加载兜底打分
fallback_scores = {}
with open(fallback_file, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        obj = json.loads(line)
        # 用 query+url+title 作为唯一键 (兼容 make_key 的逻辑，或直接提取)
        key = obj.get('query','') + obj.get('doc_text','') + obj.get('title','')
        if 'pointwise_score' in obj:
            fallback_scores[key] = obj['pointwise_score']

# 替换回原文件
updated_lines = []
with open(original_file, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        obj = json.loads(line)
        if obj.get(score_field) is None or obj.get(score_field) == -1.0:
            key = obj.get('query','') + obj.get('doc_text','') + obj.get('title','')
            if key in fallback_scores:
                obj[score_field] = fallback_scores[key]
                line = json.dumps(obj, ensure_ascii=False) + '\n'
        updated_lines.append(line)

with open(original_file, 'w', encoding='utf-8') as f:
    for line in updated_lines:
        f.write(line)
"
                echo ">>> Fallback completed and merged."
            else:
                echo ">>> Warning: Fallback output not found."
            fi
        else
            echo ">>> No missing scores found. Fallback skipped."
        fi
    fi
fi

echo ""
echo "=========================================================="
echo " [Step 4] Splitting Results by Domain"
echo "=========================================================="

if [ "$START_STEP" -le 4 ]; then
    if [ ${#DATASETS_TO_RUN[@]} -eq 0 ] && [ "$FORCE_RERUN" == "0" ]; then
        echo ">>> All requested datasets have existing results. Skipping split step."
    elif [ ! -f "$SCORED_MERGED_JSONL" ]; then
        echo ">>> Error: $SCORED_MERGED_JSONL not found. Cannot split."
        exit 1
    else
        python -c "
import json
input_file = '$SCORED_MERGED_JSONL'
benchmark = '$BENCHMARK'
output_suffix = '$OUTPUT_SUFFIX'
run_eval_data_dir = '$RUN_EVAL_DATA_DIR'
score_field = '${RANK_TYPE}_score'

files = {}
try:
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            domain = obj.get('domain')
            if not domain: continue

            if domain not in files:
                out_path = f'{run_eval_data_dir}/{benchmark}_{domain}_top100.jsonl.{output_suffix}'
                files[domain] = open(out_path, 'w', encoding='utf-8')
            files[domain].write(line)
finally:
    for f_obj in files.values():
        f_obj.close()
"
        echo "Splitting completed."
    fi
else
    echo ">>> Skipping Step 4 as requested by --start_step=$START_STEP."
fi

echo ""
echo "=========================================================="
echo " [Step 5] MTEB Offline Evaluation"
echo "=========================================================="

if [ "$START_STEP" -le 5 ]; then
    MTEB_EVAL_SCRIPT="./evaluate_mteb_from_jsonl.py" 

    for DATASET in "${DATASETS[@]}"; do
        SCORED_JSONL="${RUN_EVAL_DATA_DIR}/${BENCHMARK}_${DATASET}_top100.jsonl.${OUTPUT_SUFFIX}"
        if [ ! -f "$SCORED_JSONL" ]; then
             echo "Warning: Scored file for $DATASET not found after split! Skipping..."
             continue
        fi

        MTEB_PARAMS=$(get_mteb_params "$BENCHMARK" "$DATASET")
        read -r MTEB_TASK MTEB_SUBSET MTEB_SPLIT <<< "$MTEB_PARAMS"

        if [ "$MTEB_TASK" == "UNKNOWN" ]; then
            echo ">>> Dataset $DATASET is not mapped to an MTEB task (e.g., DL19/DL20). Falling back to pyserini TREC eval..."
            TREC_OUT_DIR="${RUN_OUT_DIR}/trec_eval_${DATASET}"
            TREC_RUN_FILE="${TREC_OUT_DIR}/${DATASET}.trec"
            
            if [ -f "${TREC_OUT_DIR}/results.txt" ] && [ "$FORCE_RERUN" == "0" ]; then
                echo ">>> [Skip] TREC evaluation already done for $DATASET."
                continue
            fi
            
            mkdir -p "$TREC_OUT_DIR"
            echo ">>> Converting JSONL to TREC format..."
            python ../benchmark/convert_jsonl_to_trec.py --input "$SCORED_JSONL" --output "$TREC_RUN_FILE" --rank_type "$RANK_TYPE"
            
            echo ">>> Running pyserini.eval.trec_eval for $DATASET..."
            # For DL19/20, use their official qrels
            QRELS="${DATASET}-passage"
            python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 "$QRELS" "$TREC_RUN_FILE" > "${TREC_OUT_DIR}/results.txt"
            continue
        fi

        MTEB_OUT_DIR="${RUN_OUT_DIR}/mteb_eval_${DATASET}"
        
        # Use find to locate the report to be perfectly robust against MTEB subdirectories
        MTEB_JSON_REPORT=$(find "$MTEB_OUT_DIR" -name "${MTEB_TASK}.json" 2>/dev/null | head -n 1)
        
        # We always re-evaluate if not skipping explicitly or if rerun is forced
        if [ -n "$MTEB_JSON_REPORT" ] && [ "$FORCE_RERUN" == "0" ]; then
             echo ">>> [Skip] MTEB evaluation already done for $DATASET. Skipping Step 4 evaluation."
             continue
        fi

        mkdir -p "$MTEB_OUT_DIR"

        echo ">>> Running MTEB offline evaluation for $DATASET ($MTEB_TASK) ..."
        # 注意这里需要根据你实际放置的目录修改路径
        python "$MTEB_EVAL_SCRIPT" \
            --mteb_task "$MTEB_TASK" \
            --subset "$MTEB_SUBSET" \
            --split "$MTEB_SPLIT" \
            --scored_jsonl "$SCORED_JSONL" \
            --score_field "${RANK_TYPE}_score" \
            --output_dir "$MTEB_OUT_DIR"
    done
else
    echo ">>> Skipping Step 5 as requested by --start_step=$START_STEP."
fi

echo ""
echo "=========================================================="
echo " [Step 6] Generating Summary Report"
echo "=========================================================="

if [ "$START_STEP" -le 6 ]; then
    TOTAL_NDCG=0
    COUNT=0

    echo -e "Dataset\tnDCG@10\tAvgLatency(s)\tHops/Total" > "$RESULTS_SUMMARY"
    echo "--------------------------------------------------------" >> "$RESULTS_SUMMARY"

    for DATASET in "${DATASETS[@]}"; do
        MTEB_PARAMS=$(get_mteb_params "$BENCHMARK" "$DATASET")
        read -r MTEB_TASK MTEB_SUBSET MTEB_SPLIT <<< "$MTEB_PARAMS"
        
        # 提取延迟数据和跳数比例 (从 scored jsonl 文件中提取 _inference_time 平均值 和调用了工具的比例)
        SCORED_JSONL="${RUN_EVAL_DATA_DIR}/${BENCHMARK}_${DATASET}_top100.jsonl.${OUTPUT_SUFFIX}"
        LATENCY_VAL="N/A"
        HOPS_VAL="N/A"
        if [ -f "$SCORED_JSONL" ]; then
            METRICS=$(python -c "
import json
import sys
try:
    total_time = 0.0
    items_with_hops = 0
    count = 0
    with open('$SCORED_JSONL', 'r') as f:
        for line in f:
            if not line.strip(): continue
            data = json.loads(line)
            if '_inference_time' in data:
                total_time += data.get('_inference_time', 0.0)
                if data.get('_hop_count', 0) > 0:
                    items_with_hops += 1
                count += 1
    if count > 0:
        print(f'{total_time/count:.4f} {items_with_hops}/{count}')
    else:
        print('N/A N/A')
except Exception:
    print('N/A N/A')
")
            read -r LATENCY_VAL HOPS_VAL <<< "$METRICS"
        fi
        
        if [ "$MTEB_TASK" == "UNKNOWN" ]; then
            TREC_OUT_DIR="${RUN_OUT_DIR}/trec_eval_${DATASET}"
            TREC_RESULTS_FILE="${TREC_OUT_DIR}/results.txt"
            
            if [ -f "$TREC_RESULTS_FILE" ]; then
                # Extract NDCG@10 from trec_eval output (e.g. "ndcg_cut_10    all    0.7321")
                NDCG_VAL=$(grep "ndcg_cut_10" "$TREC_RESULTS_FILE" | awk '{print $3}')
                if [ -n "$NDCG_VAL" ]; then
                    echo -e "${DATASET}\t${NDCG_VAL}\t${LATENCY_VAL}\t${HOPS_VAL}" >> "$RESULTS_SUMMARY"
                    TOTAL_NDCG=$(awk "BEGIN {print $TOTAL_NDCG + $NDCG_VAL}")
                    ((COUNT++))
                else
                    echo -e "${DATASET}\tMissing (Parse Error)\t${LATENCY_VAL}\t${HOPS_VAL}" >> "$RESULTS_SUMMARY"
                fi
            else
                echo -e "${DATASET}\tMissing\t${LATENCY_VAL}\t${HOPS_VAL}" >> "$RESULTS_SUMMARY"
            fi
            continue
        fi
        
        MTEB_OUT_DIR="${RUN_OUT_DIR}/mteb_eval_${DATASET}"
        MTEB_JSON_REPORT=$(find "$MTEB_OUT_DIR" -name "${MTEB_TASK}.json" 2>/dev/null | head -n 1)
        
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
            echo -e "${DATASET}\t${NDCG_VAL}\t${LATENCY_VAL}\t${HOPS_VAL}" >> "$RESULTS_SUMMARY"
            
            if [[ ! -z "$NDCG_VAL" ]]; then
                TOTAL_NDCG=$(awk "BEGIN {print $TOTAL_NDCG + $NDCG_VAL}")
                ((COUNT++))
            fi
        else
            echo -e "${DATASET}\tMissing\t${LATENCY_VAL}\t${HOPS_VAL}" >> "$RESULTS_SUMMARY"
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
else
    echo ">>> Skipping Step 6 as requested by --start_step=$START_STEP."
fi