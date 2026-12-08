<div align="center">

# TALRanker

**Tool-Adaptive LLM Reranker**

</div>

Code for [*Tool-Adaptive LLM Reranker*](https://arxiv.org/abs/2607.10555) accepted by **AAAI 2027**.

TALRanker scores each query–document pair independently. It can return a relevance score directly or call an external search tool, incorporate the retrieved evidence, and then score the document. The routing decision is learned as part of a token-level Markov decision process. The final score is the probability of `yes` normalized over the `yes` and `no` tokens.

Training has two stages. **Language-preserving warm-up** combines binary cross-entropy on the terminal relevance token with a masked KL penalty that keeps the preceding token distributions close to those of the reference model. **Cost-aware GRPO** rewards accurate, well-formed trajectories, charges for each search call, and penalizes large errors more heavily when the model scores without searching. Correct direct scores earn the accuracy reward without incurring the search cost.

## Quick start

Run a pointwise evaluation on SciFact from the repository root. This example uses the base Qwen3-4B model to demonstrate the workflow. Use a trained TALRanker checkpoint with the searchwise pipeline to evaluate the learned routing policy.

Use an environment with CUDA, a compatible PyTorch installation, and an NVIDIA GPU. The dependency list includes FlashAttention, which may require a compatible CUDA build environment.

```bash
python -m pip install -r requirements.txt

python benchmark/prepare_eval_data_mteb.py \
  --mteb_task SciFact --subset default --split test \
  --output eval_data/scifact.jsonl --download

python labeling.py \
  -m Qwen/Qwen3-4B -r pointwise -p _v2 \
  -e eval_data/scifact.jsonl -d eval_data/ -b doc_text

python benchmark/evaluate_mteb_from_jsonl.py \
  --mteb_task SciFact --subset default --split test \
  --scored_jsonl eval_data/scifact.jsonl.scored \
  --score_field pointwise_score --output_dir results/scifact
```

The first command after installation prepares BM25 candidates. The scorer adds `pointwise_score` to each query–document row, and the evaluator writes the MTEB metric report to `results/scifact/`.

## Training

The paper uses MS MARCO passage pairs for warm-up and a 10,000-example subset for GRPO. Prepare both training inputs from the repository root. The empty `-e` value skips preparing a separate local evaluation set.

```bash
python create_dataset.py -d msmarco -p _v2 -r pointwise -e ""
python create_dataset.py -d msmarco -p _v2 -r searchwise -e ""
```

The trainer expects a DeepSpeed configuration at `configs/ds_zero3_config.json` when using the default ZeRO-3 setup. Supply that configuration before launching training. GRPO rollouts also need a working search backend. The paper uses Perplexity Pro Search, and the checked-in client contains a credential placeholder. Configure the search client locally before running tool-enabled training or inference.

| Stage | Training entry point | Implementation |
| --- | --- | --- |
| Language-preserving warm-up | `train.py -r pointwise -t ce -kl 0.01`, initialized from a Qwen3 base model | [Pointwise trainer](trainers/pointwise_trainer.py) |
| Cost-aware GRPO | `train.py -r searchwise -ms 10000 -kl 0.02`, initialized from the warm-up checkpoint | [Search trainer](trainers/rerank_trainer.py) |

The stage commands in [`run.sh`](run.sh) show the distributed launch syntax and checkpoint handoff. In searchwise mode, `-kl` sets the per-call penalty and `-ms` limits the number of training examples selected by the entry point.

## Benchmark evaluation

The benchmark scripts cover BEIR, BRIGHT, and TREC Deep Learning 2019/2020. To evaluate a trained TALRanker model, set `MODEL_PATH` to the absolute path of a vLLM-loadable checkpoint and run the following from the repository root.

```bash
cd benchmark
bash eval_pipeline_mteb.sh \
  --benchmark bright --dataset biology \
  --lora_path "$MODEL_PATH" --rank_type searchwise
```

The pipeline prepares retrieval candidates, runs [`labeling_rerun.py`](labeling_rerun.py) in passes so unfinished examples can continue after a tool response, and evaluates the resulting scores with MTEB. See the [offline evaluation guide](benchmark/OFFLINE_EVALUATION_GUIDE.md) for JSONL formats and the [pointwise](benchmark/Pointwise/README.md) and [listwise](benchmark/Listwise/README.md) guides for baseline runs.

## Paper results

| Model | DL19 NDCG@10 | DL20 NDCG@10 | BEIR avg. NDCG@10 | BRIGHT avg. NDCG@10 | BRIGHT queries/hour |
| --- | ---: | ---: | ---: | ---: | ---: |
| TALRanker-4B | 76.6 | 74.7 | 46.0 | 28.2 | 977 |
| TALRanker-8B | 77.4 | 76.6 | 46.3 | 29.7 | 778 |

Ranking scores come from Tables 1 and 3 of the paper. The BRIGHT throughput measurements use a single GPU and exclude time spent waiting for external API responses.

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
