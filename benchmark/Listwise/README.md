# Direct-Rank Listwise

Install dependencies from the project root:

```bash
pip install -r ../requirements.txt
```

This folder supports:

- `reason-rank` (CoT): `prompt_mode=rank_GPT_reasoning`
- `direct-rank` (non-cot): `prompt_mode=rank_GPT`

## Core files

- `run_rank_llm.py` (main inference pipeline)
- `rerank/` (listwise reranking core)
- `data.py`, `utils.py`, `trec_eval.py`, `index_and_topics.py`
- `listwise_prompt_r1.toml`

## Quick start

```bash
cd Listwise
bash run_reason_rank.sh
bash run_direct_rank.sh
```

## Retrieval results placement

Listwise expects TREC-format retrieval runs under:

- `runs/{dataset}/{retrieval_results_name}`

Example:

- `runs/economics/bm25_top100.txt`
- `runs/biology/bm25_top100.txt`

Then run with:

- `RETRIEVAL_RESULTS_NAME=bm25_top100.txt bash run_reason_rank.sh`
- `RETRIEVAL_RESULTS_NAME=bm25_top100.txt bash run_direct_rank.sh`

If you copied retrieval files in this project, they are located at:

- `Listwise/runs/{dataset}/gpt4_query_bm25_top100.txt`
- `Listwise/runs/{dataset}/original_query_bm25_top100.txt`

## Notes

- `config.py` is now portable (no hardcoded absolute project path).
- You can set `WORKSPACE_DIR` env var when needed:
  - `WORKSPACE_DIR=/your/workspace bash run_reason_rank.sh`
