# TALRanker: Tool-Adaptive LLM Reranker

Generative Large Language Models (LLMs) have revolutionized information retrieval, yet their strictly parametric nature frequently leads to severe factual hallucinations when confronted with complex queries beyond their epistemic boundaries. While external tool-calling can mitigate this, indiscriminately invoking search tools for every document during reranking incurs prohibitive latency overheads, creating an intractable accuracy-efficiency dilemma. To address this challenge, we propose TALRanker, a novel framework that formalizes pointwise relevance scoring as an agentic Markov decision process. We optimize it via a two-stage training paradigm. An initial warm-up utilizes a language-preserving hybrid loss to prevent the catastrophic forgetting of native generative capacities. Subsequently, an asymmetric cost-aware reward in reinforcement learning forces the policy to autonomously bypass tools for maximum efficiency when confident, while selectively retrieving external evidence to avert severe hallucination penalties when uncertain. Extensive evaluations demonstrate that TALRanker achieves state-of-the-art performance across standard and reasoning-intensive retrieval benchmarks, matching throughput with pointwise rerankers while outperforming parameter-heavy reasoning models.

<p align="center">
  <a href="assets/intro_efficiency_vs_ndcg.pdf">
    <img src="assets/intro_efficiency_vs_ndcg.png" alt="Reranking efficiency and accuracy comparison: NDCG@10 versus throughput in queries per hour across model sizes." width="700">
  </a>
</p>

<p align="center">
  <em>Efficiency-accuracy trade-off across rerankers and model sizes. Higher throughput and NDCG@10 are better.</em>
  <a href="assets/intro_efficiency_vs_ndcg.pdf">View PDF</a>
</p>

<details>
<summary><b>Directory Structure</b></summary>

```
rankingllm-paper/
├── train.py                  # Main training entry point
├── create_dataset.py         # Dataset preparation (pointwise / eval)
├── labeling.py               # Pointwise/reasonwise inference with vLLM
├── labeling_rerun.py         # Agentic multi-hop searchwise inference
├── run.sh                    # Example training & evaluation pipeline
├── setup.py                  # Package setup
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker build instructions
│
├── datamanagers/
│   ├── base.py               # Prompt formatting, pointwise datasets, collators
│   └── pair.py               # Pairwise prompt / collator
│
├── trainers/
│   ├── pointwise_trainer.py  # PointwiseRankingTrainer (HuggingFace Trainer)
│   ├── rerank_trainer.py     # SearchTrainer (GRPO-based agentic training)
│   └── selector.py           # Trainer factory (pointwise / searchwise / SFT)
│
├── utils/
│   ├── tools.py              # deal_example, read_jsonl, str2bool, etc.
│   ├── scoring.py            # Pointwise scoring (yes/no logits), vLLM helpers
│   ├── model_builder.py      # Model & tokenizer construction (HF + LoRA)
│   ├── llm_interface.py      # OpenAI / vLLM / Perplexity API wrappers
│   ├── search_tools.py       # Search tool schemas, query parsing, stop criteria
│   ├── retrival.py           # Perplexity & DuckDuckGo search functions
│   └── add_jinja.py          # Inject chat template into tokenizer config
│
├── prompts/
│   ├── prompt_pointwise_v2.toml
│   ├── prompt_reasonwise_v2.toml
│   └── prompt_searchwise_v2.toml
│
├── evaluations/
│   └── eval.py               # Pairwise accuracy evaluation script
│
└── benchmark/
    ├── prepare_eval_data_mteb.py   # Export MTEB datasets to JSONL
    ├── evaluate_mteb_from_jsonl.py # Offline MTEB evaluation from scored JSONL
    ├── eval_pipeline_mteb.sh       # Pipeline: BEIR/BRIGHT/DL evaluation
    ├── eval_pipeline_pointwise.sh  # Pipeline: pointwise baseline
    ├── eval_pipeline_listwise.sh   # Pipeline: listwise baseline
    ├── OFFLINE_EVALUATION_GUIDE.md
    ├── Listwise/
    └── Pointwise/
```

</details>

## Environment Setup

### Option 1: Manual Install
```bash
pip install -r requirements.txt
```

### Option 2: Docker
```bash
docker build -t talranker .
```

**Key dependencies:**
- `vllm>=0.8.5` - High-throughput LLM inference
- `trl>=1.1.0` - GRPO training
- `deepspeed>=0.17.4` - Multi-GPU distributed training
- `transformers`, `peft` - Model loading & LoRA
- `datasets` - HuggingFace dataset loading
- `mteb==1.32.0` - Standard retrieval evaluation

---

## Execution Pipeline

The full training + evaluation workflow is defined in `run.sh`:

```bash
timestamp=$(date +%s)
save_model_path=s3://finetuned/papers/$TASK_USERNAME-$timestamp/
model=Qwen/Qwen3-4B
prompt=_v2

# ============================== stage 1: warmup labels ==============================
suffix=stage1
loss=ce 
dataset=msmarco

# train:
python create_dataset.py -d $dataset -p $prompt
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py -d $dataset -t $loss -m $model --epoch 1 -bs 2 -lr 1e-6 --is_lora False


# # ============================== stage 2: grpo labels ==============================
model=checkpoints/$model/SFT-pointwise-msmarco-ce/checkpoint-3132
dataset=msmarco
reward=mse
sample_size=10000

# train:
python create_dataset.py -d $dataset -p $prompt -r searchwise
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py -d $dataset -t $reward -m $model --epoch 1 -bs 2 -lr 5e-7 -r searchwise -ms $sample_size --gradient_checkpointing True  --is_lora False

```

---

<details>
<summary><b>▶ Stage 1: Create Dataset (create_dataset.py)</b></summary>

```bash
python create_dataset.py -d <dataset_name> -p <prompt_version>
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-d, --data_type` | `msmarco,newhuman_train` | Dataset name(s), comma-separated for mixing |
| `-r, --rank_type` | `pointwise` | `pointwise` or `searchwise` |
| `-p, --prompt` | `_v2` | Prompt template version |
| `-e, --eval_path` | `coverage_plus` | Eval dataset name (saved as `<eval_path>-eval`) |
| `-qf, --query_features` | `""` | Extra query fields (comma-separated) |
| `-df, --docs_features` | `""` | Extra document fields (comma-separated) |

**Output:** Creates `./datasets/<data_type>-<rank_type>-sft/` (HuggingFace Dataset on disk).

**Supported data types:**
- `msmarco` - MS MARCO passage ranking (Tevatron)
- Any custom `.jsonl` file under `./datasets/`

</details>

<details>
<summary><b>▶ Stage 2: Pointwise Warmup Training (train.py)</b></summary>

```bash
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py \
    -d <dataset> -t <loss_type> -m <model_name> --epoch 1 -bs 2 -lr 1e-6 --is_lora False
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-d, --data_type` | `curation` | Training dataset name |
| `-r, --rank_type` | `pointwise` | `pointwise`, `searchwise`, or `reasonwise` |
| `-m, --model_name` | `Qwen/Qwen3-8B` | HuggingFace model ID or local path |
| `-t, --loss_type` | `ce` | Loss: `ce` (BCE), `mse`, `hinge`, `pairwise` |
| `-w, --mse_weight` | `0.0` | Auxiliary MSE regression weight |
| `-kl, --kl_weight` | `0.01` | KL divergence penalty weight vs reference model |
| `-l, --max_length` | `1024` | Max token length for prompt |
| `-bs, --batch_size` | `1` | Per-device batch size |
| `--gradient_accumulation_steps` | `8` | Gradient accumulation |
| `-lr, --learning_rate` | `5e-6` | Learning rate |
| `--epoch` | `1` | Number of epochs |
| `--gradient_checkpointing` | `True` | Enable gradient checkpointing |
| `--is_cls` | `False` | Use `AutoModelForSequenceClassification` |
| `--is_lora` | `True` | Enable LoRA fine-tuning |
| `--is_hf` | `True` | Use HuggingFace Trainer |
| `-z, --zero` | `3` | DeepSpeed ZeRO stage |
| `-e, --eval_path` | `""` | Eval dataset path |
| `-b, --generation_backend` | `hf` | `hf` or `vllm` (for searchwise) |

**Checkpoint saved to:** `./checkpoints/<model_name>/SFT-pointwise-<data_type>-<loss_type>/`

</details>

<details>
<summary><b>▶ Stage 3: Searchwise GRPO Training (train.py)</b></summary>

```bash
python create_dataset.py -d <dataset> -p <prompt_version> -r searchwise
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py \
    -d <dataset> -t <reward_type> -m <checkpoint_path> \
    --epoch 1 -bs 2 -lr 5e-7 -r searchwise \
    -ms <sample_size> --gradient_checkpointing True --is_lora False
```

This uses `SearchTrainer` (GRPO-based) to train the model to:
- Generate `<tool_call>` for external search
- Process `<tool_response>` results
- Output final `<answer>yes/no</answer>` with calibrated scores

Reward functions:
- **Format reward**: Ensures valid XML structure (`<tool_call>`, `<reasoning>`, `<answer>`)
- **Accuracy reward**: `1.0 - |pred_score - ground_truth|` (with penalty for incorrect 0-hop)
- **Hop penalty**: `-hop_penalty × num_hops` to discourage excessive tool calls

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-r, --rank_type` | `pointwise` | Set to `searchwise` |
| `-ms, --max_steps` | `-1` | Max training steps (-1 = full dataset) |
| `-kl, --kl_weight` | `0.01` | Used as hop penalty in searchwise mode |

</details>

<details>
<summary><b>▶ Stage 4: Multi-hop Evaluation (labeling_rerun.py)</b></summary>

For searchwise/agentic models that perform tool-augmented multi-hop reasoning:

```bash
python labeling_rerun.py \
    -i <input_jsonl> -o <output_jsonl> \
    -m <model_path> \
    -p ./prompts/prompt_searchwise_v2.toml \
    -r searchwise
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-i, --input_file` | (required) | Input JSONL (with query + docs) |
| `-o, --output_file` | (required) | Output JSONL with scores |
| `-m, --model` | (required) | Model path (HF checkpoint or LoRA) |
| `-p, --prompt_template` | `./prompts/prompt_searchwise_v2.toml` | Prompt template |
| `-bs, --batch_size` | `10000` | Batch size |
| `-mh, --max_hops` | `3` | Max tool-call hops per query |
| `-l, --max_length` | `8192` | Max context length |
| `-c, --max_response` | `1024` | Max new tokens per generation |
| `-df, --doc_features` | `title,passage` | Document features |
| `-nd, --num_docs_per_search` | `3` | Docs retrieved per search query |
| `-r, --rank_type` | `searchwise` | Score key suffix (e.g., `searchwise_score`) |
| `-tk, --thinking` | `False` | Enable thinking mode |

**Multi-pass behavior:** The script is designed to be run multiple times. Each run processes one "hop":
1. Skips samples with `_status: "finished"`
2. For unfinished samples, runs one hop of LLM inference
3. If `</answer>` → extracts score from logits, marks finished
4. If `<tool_call>` → executes search, appends `<tool_response>`, pauses for next run

</details>

<details>
<summary><b>▶ Pointwise Scoring (labeling.py)</b></summary>

For standard pointwise/reasonwise scoring with vLLM:

```bash
python labeling.py \
    -m <model_path> \
    -r pointwise -p _v2 \
    -c 1024 -t 0.7 -tk True \
    -rollout 3 -e <eval_dataset> -bs 5000
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-m, --model` | `Qwen/Qwen3-8B` | Model path |
| `-r, --rank_type` | `pointwise` | `pointwise` or `reasonwise` |
| `-p, --prompt` | `_v2` | Prompt version |
| `-e, --file_path` | `coverage_plus` | Input JSONL (in `./datasets/`) |
| `-l, --max_length` | `8192` | Max prompt tokens |
| `-c, --completion_length` | `5` | Max completion tokens |
| `-bs, --batch_size` | `10000` | Batch size |
| `-t, --temperature` | `0` | Sampling temperature |
| `-tk, --thinking` | `False` | Enable thinking mode |
| `-rollout` | `1` | Number of rollouts per sample |
| `-b, --body_key` | `passage` | Document body field name |
| `-qf, --query_features` | `""` | Query feature fields |
| `-df, --docs_features` | `""` | Document feature fields |
| `-n, --suffix_name` | `scored` | Output file suffix |

Output: `<file_path>.jsonl.<suffix_name>` with added `{rank_type}_score` and `{rank_type}_reason` fields.

</details>

---

## Evaluation

**1. Prepare eval data:**
```bash
python benchmark/prepare_eval_data_mteb.py \
    --mteb_task SciFact --output eval_data/scifact.jsonl --download
```

**2. Score with your model** (use `labeling.py` or `labeling_rerun.py`)

**3. Run MTEB evaluation:**
```bash
python benchmark/evaluate_mteb_from_jsonl.py \
    --mteb_task SciFact --subset default --split test \
    --scored_jsonl output_scored.jsonl --output_dir results/
```

**4. One-click pipeline:**
```bash
bash benchmark/eval_pipeline_mteb.sh \
    --benchmark beir --dataset all \
    --lora_path <path_to_checkpoint> \
    --rank_type pointwise
```

See `benchmark/OFFLINE_EVALUATION_GUIDE.md` for full details.

## Citation

```bibtex
@misc{liu2026tooladaptivellmreranker,
      title={Tool-Adaptive LLM Reranker}, 
      author={Zichuan Liu and Ruijin Hua},
      year={2026},
      eprint={2607.10555},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2607.10555}, 
}
```
