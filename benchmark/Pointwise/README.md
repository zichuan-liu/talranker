# Direct-Rank Pointwise

Install dependencies from the project root:

```bash
pip install -r ../requirements.txt
```

## Core files

- `direct_pointwise.py`
  - `DirectPointwiseReranker`: unified pointwise reranker for both `cot` and `non_cot`
  - Core methods:
    - `_build_prompt`: switch CoT/direct prompt format
    - `_process_with_vllm`: run vLLM generation and parse true/false score
    - `_score_from_final_logits`: compute probability score from true/false logits
    - `_fix_incomplete_cot`: CoT fallback for incomplete `</think>` generation
- `prompts.py`
  - dataset-level prompt templates (`get_prompt`)
- `run_mteb_pointwise.py`
  - MTEB evaluation entry for pointwise reranking

## Quick start

```bash
cd Pointwise
python run_mteb_pointwise.py \
  -d BrightRetrieval \
  -s biology \
  -m Lux1997/Direct-Point-4B \
  --mode non_cot \
  -n 1
```

CoT mode:

```bash
python run_mteb_pointwise.py \
  -d BrightRetrieval \
  -s biology \
  -m Lux1997/Direct-Point-4B \
  --mode cot \
  -n 1
```

One-click:

```bash
bash run_pointwise.sh
```

Before first run, download retrieval files from `jhu-clsp/rank1-run-files` and place them under:

- `Pointwise/rank1-run-files`

## BM25 retrieval file location (Pointwise)

`run_mteb_pointwise.py` reads a JSON retrieval file as `previous_results`.

- Preferred: pass explicit path with `--previous_results ./rank1-run-files/<file>.json`
- Or auto-resolve from `--run_files_dir` using:
  - Bright: `{run_files_dir}/{subtask}_bm25_long_False/score.json`
  - BEIR: `{run_files_dir}/{dataset}_default_predictions.json`

JSON format must be:

```json
{
  "query_id": {
    "doc_id_1": 12.34,
    "doc_id_2": 10.01
  }
}
```
