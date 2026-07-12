# Offline Evaluation Guide: Connecting External Scorers to MTEB

This guide explains how to **decouple model inference (scoring)** from **MTEB metric computation (NDCG/MAP, etc.)**.
With this approach, you can use any custom Python program (or even a standalone pipeline) to process text and compute scores, then leverage MTEB's robust infrastructure to generate standard academic evaluation reports.

## Requirements

Before running the scripts in this directory, ensure your environment has the latest version of `mteb` and its dependencies. Since MTEB's evaluation protocol was recently refactored, we recommend installing **MTEB v1.14+ or 2.x**.

```bash
pip install -U mteb==1.32.0 datasets huggingface_hub
pip install -U datasets==4.8.4 
```

## Core Workflow
The entire process consists of three independent steps:
1. **Prepare Data**: Assemble the evaluation dataset and first-stage candidate `docs` (e.g., BM25 top-100).
2. **External Scoring**: Use your own inference code (e.g., `labeling.py`) to score the data and output a JSONL with `score` fields.
3. **Offline Evaluation**: Use the universal evaluation script to extract scores and inject them into MTEB, generating standard metrics in seconds.
4. **(Optional) Automated Pipeline**: Use Bash scripts to evaluate all subsets of BEIR / BRIGHT / DL with a single command.

---

## Step 1: Prepare Scoring Data

You can use `prepare_eval_data_mteb.py` to assemble MTEB datasets (queries & corpus) with first-stage retrieval results into a JSONL file containing concrete text.

Since we no longer depend on Pyserini and a local Java Lucene environment, the script automatically downloads BM25 initial retrieval (Top-100) from the Hugging Face repository `jhu-clsp/rank1-run-files` as the first-stage score dictionary.

```bash
python prepare_eval_data_mteb.py \
    --mteb_task SciFact \
    --output eval_data/beir_scifact_top100.jsonl \
    --download
```

**Alternatively**, if you use the Pipeline workflow, the pipeline script will automatically batch-download and assemble data for all subsets.

---

## Step 2: External Scoring with Your Program

Now, you can use **your own Python program** (e.g., your `labeling.py`) to read the JSONL file from Step 1 and perform inference/scoring.

**Required Format:** 
After your program finishes, the output JSONL file (e.g., `output_scored.jsonl`) **must contain at least the following three fields per line** (various naming conventions are supported):
- Query ID: `query_id` (or `qid`, `id`)
- Document ID: `doc_id` (or `did`)
- Score: `score` 

Example `output_scored.jsonl`:
```json
{"query_id": "q1", "doc_id": "d1", "score": 0.985, "domain": "scifact", "query": "...", "doc_text": "..."}
{"query_id": "q1", "doc_id": "d2", "score": -1.234, "domain": "scifact", "query": "...", "doc_text": "..."}
```
*(Note: The JSONL can retain all original fields; the MTEB offline evaluation script will automatically extract and recognize IDs and scores)*

---

## Step 3: Offline MTEB Metric Computation

With the scored JSONL file, we can have MTEB directly "look up" scores from a table, completely bypassing slow model inference and eliminating the need to manually provide QRELs (ground-truth labels) files!

We provide a powerful command-line script in the toolkit: `evaluate_mteb_from_jsonl.py`.

**Usage:**
```bash
python evaluate_mteb_from_jsonl.py \
    --mteb_task SciFact \
    --subset default \
    --split test \
    --scored_jsonl output_scored.jsonl \
    --output_dir results/my_offline_eval
```

**Parameter Descriptions:**
- `--mteb_task`: Official MTEB task name (e.g., `SciFact`, `FiQA2018`, `BrightRetrieval`)
- `--subset`: Subset name (BEIR is typically `default`; BRIGHT uses `biology`, `leetcode`, etc.)
- `--split`: Evaluation split (BEIR is typically `test`; BRIGHT is `standard`. **Note:** the QuoraRetrieval dataset in BEIR only has a `dev` split)
- `--scored_jsonl`: Path to the scored JSONL file you produced in Step 2
- `--output_dir`: Directory for saving MTEB standard JSON evaluation reports

**Network Tips:**
If the server cannot connect to HuggingFace and automatic download of `rank1-run-files` fails, configure the environment variable `HF_ENDPOINT=https://hf-mirror.com`, or manually clone:
```bash
git clone https://hf-mirror.com/datasets/jhu-clsp/rank1-run-files
```

After running, you will get MTEB JSON reports that are completely format-compatible with other open-source models, ready for comparison or extracting `ndcg_at_10`.

---

## Step 4 (Advanced): One-Click Benchmark Evaluation

If you need to evaluate an entire Benchmark at once (e.g., all 11 BEIR datasets, all BRIGHT disciplines, or DL19/DL20), we provide a pipeline script deeply integrated with MTEB: `eval_pipeline_mteb.sh`.

This script automatically handles: auto-download rank1-run-files first-stage retrieval → batch LLM scoring → MTEB Mappings conversion → MTEB metric evaluation!

**Special Note: For Agentic Multi-hop Inference Models (searchwise)**
The pipeline natively supports Agentic evaluation with real search operations triggered via `<tool_call>`! When `--rank_type searchwise` is passed, the script automatically mounts the memory-enabled, externally-interactive `labeling_rerun.py` script, initiating an autonomous reasoning loop with up to 3 hops that continues until all models infer a final `<answer>`.

**Usage (e.g., evaluating BEIR / DL full set, or testing searchwise multi-hop):**
```bash
# Evaluate BEIR (single-step Pointwise)
bash eval_pipeline_mteb.sh \
  --benchmark beir \
  --dataset all \
  --lora_path /root/rankingllm/checkpoints/Qwen/Qwen3-8B/SFT-pointwise-... \
  --prompt_file _v2 \
  --rank_type pointwise

# Evaluate BRIGHT (testing search-capable multi-hop Agent)
bash eval_pipeline_mteb.sh \
  --benchmark beir \
  --dataset all \
  --lora_path /root/rankingllm/checkpoints/root/qwen4b-stage1/SFT-searchwise-sbs_offline_evalset-mse/checkpoint-937 \
  --prompt_file _v2 \
  --rank_type searchwise \
  --start_step 3
```

**Other Key Parameter Descriptions:**
* `--completion_length <int>`: (Extremely important for `searchwise`) Specifies the maximum number of tokens to generate. If set too short (e.g., the default 5), the model will be forcibly truncated before finishing `<tool_call>` or a complete `<answer>`, resulting in all scores being `-1.0`. Recommended: `searchwise` → `1024`, `pointwise` → `5`.
* `--start_step <1~6>`: Resume-from-checkpoint functionality. If your inference (scoring) phase ran for a long time but a later step failed, you can use this parameter to resume directly from a specific step, skipping completed parts:
  * `1` - Data Preparation
  * `2` - Model Inference / Scoring
  * `3` - Pointwise Fallback for Missing Scores
  * `4` - Split Data by Domain
  * `5` - MTEB Metric Evaluation
  * `6` - Generate Summary Report
  *(e.g., passing `--start_step 5` will directly use the cached `_scored.jsonl` for metric computation)*

**It will automatically produce a summary report similar to the following:**
```text
Dataset	nDCG@10	AvgLatency(s)	Hops/Total
--------------------------------------------------------
trec-covid	0.8213	1.2543	35/100
nfcorpus	0.3541	1.1211	12/100
fiqa	0.4215	1.3211	42/100
...
--------------------------------------------------------
Average	0.5323	
=== MTEB Average nDCG@10 across 11 subsets: 0.5323 ===
```

---

## Step 5 (Baseline): Pointwise Baseline Evaluation (BRIGHT & BEIR & DL)

For evaluation sets like BRIGHT and BEIR that depend on standard first-stage retrieval files (e.g., BM25 Top-100), we provide a native evaluation script `run_mteb_pointwise.py` in the `benchmark2/Pointwise` directory.

**Prerequisites:**
Before the first run, you need to download the first-stage retrieval candidates from Hugging Face (`jhu-clsp/rank1-run-files` repository) and place them in the `benchmark2/Pointwise/rank1-run-files` directory.

**If you want to run the entire Benchmark collection with a single command—just like we run our own models—you can use the newly provided automated pipeline script:**
```bash
cd benchmark
bash eval_pipeline_pointwise.sh --benchmark beir --dataset all --model_name Lux1997/Direct-Point-4B --mode non_cot --num_gpus 1
bash eval_pipeline_pointwise.sh --benchmark bright --dataset all --model_name Lux1997/Direct-Point-4B --mode non_cot --num_gpus 1
bash eval_pipeline_pointwise.sh --benchmark dl --dataset all --model_name Lux1997/Direct-Point-4B --mode non_cot --num_gpus 1
```

This `eval_pipeline_pointwise.sh` script, like `eval_pipeline_mteb.sh`, automatically routes datasets, calls the underlying execution scripts, and finally produces a unified Markdown table summary report containing `nDCG@10`, `AvgLatency(s)`, and `Hops/Total` (since it is pure Pointwise inference, the Hops/Total column is fixed to `0/total` for formatting alignment)!

Additionally, Baseline evaluation now also prints **total time** and **average per-sample latency** for each batch inference in real-time on the console, just like `labeling.py`, facilitating performance evaluation.

**Advanced Manual Parameter Descriptions:**
If you need to run a specific subset individually:
- **Chain-of-Thought Mode (CoT)**: Replace `--mode non_cot` with `--mode cot`; the model will generate a `<think>...</think>` reasoning process before outputting a score.
- **Custom Retrieval Files**: `run_mteb_pointwise.py` by default automatically looks for the corresponding dataset's `.json` candidate set under `rank1-run-files`. If you want to specify your own generated candidate set, you can explicitly override it using `--previous_results path/to/your_file.json`.

---

## Step 6 (Baseline): Listwise Baseline Evaluation

In addition to the Pointwise Baseline, we have integrated third-party baseline solutions based on Listwise Reranking (e.g., RankLLM architectures) in the `benchmark/Listwise` directory.

Similar to Pointwise, you can use the one-click pipeline script `eval_pipeline_listwise.sh` to automate evaluation of the entire Benchmark and generate a summary report:

```bash
cd benchmark
bash eval_pipeline_listwise.sh --benchmark beir --dataset all --model_name path/to/your/listwise-model --mode non_cot --num_gpus 1
bash eval_pipeline_listwise.sh --benchmark bright --dataset all --model_name path/to/your/listwise-model --mode non_cot --num_gpus 1
bash eval_pipeline_listwise.sh --benchmark dl --dataset all --model_name path/to/your/listwise-model --mode non_cot --num_gpus 1
```

This script automatically executes the following process:
1. Iterates over the requested benchmark datasets.
2. Switches to the `Listwise` directory and calls `run_direct_rank.sh` for batch LLM inference.
3. Extracts `nDCG@10` and total elapsed time from `Listwise/results/{dataset}.json`.
4. Aggregates and generates a consistently-formatted Markdown table report (in the `results_listwise/{model_name}/` directory).

*(Note: Since Listwise methods themselves do not use tool calls, and the time measurement scope is the total elapsed time for the entire test set, the `Hops/Total` column in the summary table is fixed to `0/N/A`)*