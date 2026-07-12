#!/usr/bin/env bash
set -euo pipefail
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
# =====================================================================
# Direct-Rank: 自动化评估 BrightRetrieval 和 BEIR Benchmark 脚本
# =====================================================================

# 可以通过第一个参数指定 mode，默认为 non_cot
MODE="${1:-non_cot}" 
MODEL_NAME="${MODEL_NAME:-Lux1997/Direct-Point-4B}"
NUM_GPUS="${NUM_GPUS:-1}"

# 切换到脚本所在目录 (即 Pointwise 目录)
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "=================================================="
echo "🚀 开始自动评测任务..."
echo "Mode      : $MODE"
echo "Model     : $MODEL_NAME"
echo "GPUs      : $NUM_GPUS"
echo "=================================================="

# 检查一阶检索结果是否存在
if [ ! -d "rank1-run-files" ] || [ -z "$(ls -A rank1-run-files 2>/dev/null)" ]; then
    echo "⚠️ 警告: 未检测到 rank1-run-files 数据！正在通过 huggingface_hub 自动下载..."
    
    # 使用 Python 脚本调用 huggingface_hub 下载数据集
    python3 -c "
try:
    from huggingface_hub import snapshot_download
except ImportError:
    import os
    print('Installing huggingface_hub...')
    os.system('pip install -U huggingface_hub')
    from huggingface_hub import snapshot_download

print('Downloading jhu-clsp/rank1-run-files dataset from HuggingFace...')
snapshot_download(
    repo_id='jhu-clsp/rank1-run-files',
    repo_type='dataset',
    local_dir='rank1-run-files',
    local_dir_use_symlinks=False
)
"
    if [ $? -ne 0 ]; then
        echo "❌ 自动下载失败！可能是网络连接或代理问题。"
        echo "请您手动执行以下命令进行下载："
        echo "git clone https://huggingface.co/datasets/jhu-clsp/rank1-run-files rank1-run-files"
        exit 1
    fi
    echo "✅ 数据下载成功！"
fi

# ==========================================
# 1. 评估 BrightRetrieval Benchmark
# ==========================================
# 这里列出了代码(prompts.py)中涉及的 Bright 子任务
BRIGHT_SUBTASKS=(
    "biology" 
    "aops" 
    "leetcode" 
    "pony" 
    "theoremqa_questions" 
    "theoremqa_theorems"
    # 如果您有其它需要测的子集，可以在这里继续添加
)

echo ""
echo ">>> [1/2] 开始评估 BrightRetrieval Benchmark <<<"
for SUBTASK in "${BRIGHT_SUBTASKS[@]}"; do
    echo "--------------------------------------------------"
    echo "-> Running BrightRetrieval | Subtask: $SUBTASK"
    echo "--------------------------------------------------"
    DATASET="BrightRetrieval" \
    SUBTASK="$SUBTASK" \
    MODE="$MODE" \
    MODEL_NAME="$MODEL_NAME" \
    NUM_GPUS="$NUM_GPUS" \
    bash run_pointwise.sh || echo "❌ 运行 $SUBTASK 时发生错误，继续下一个任务..."
done

# ==========================================
# 2. 评估 BEIR Benchmark
# ==========================================
# 这里列出了代码(prompts.py)中支持的 BEIR 数据集列表
BEIR_DATASETS=(
    "ArguAna"
    "ClimateFEVER"
    "DBPedia"
    "FEVER"
    "FiQA2018"
    "HotpotQA"
    "NFCorpus"
    "NQ"
    "QuoraRetrieval"
    "SCIDOCS"
    "SciFact"
    "TRECCOVID"
    "Touche2020"
)

echo ""
echo ">>> [2/2] 开始评估 BEIR Benchmark <<<"
for DATASET in "${BEIR_DATASETS[@]}"; do
    echo "--------------------------------------------------"
    echo "-> Running BEIR | Dataset: $DATASET"
    echo "--------------------------------------------------"
    DATASET="$DATASET" \
    SUBTASK="default" \
    MODE="$MODE" \
    MODEL_NAME="$MODEL_NAME" \
    NUM_GPUS="$NUM_GPUS" \
    bash run_pointwise.sh || echo "❌ 运行 $DATASET 时发生错误，继续下一个任务..."
done

echo ""
echo "=================================================="
echo "🎉 所有评测运行完毕！"
echo "请前往 Pointwise/results/ 目录下查看生成的结果文件（包含 ndcg_at_10 的指标）。"
echo "=================================================="
