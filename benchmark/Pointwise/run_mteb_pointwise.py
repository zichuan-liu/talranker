#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os

import mteb
from mteb import MTEB

from direct_pointwise import DirectPointwiseReranker, set_runtime_env
from prompts import BEIR_DATASETS, get_prompt, validate_json


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


import json

def load_and_clean_previous_results(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    cleaned = {}
    for qid, docs in data.items():
        # Handle bright edge cases where QID might have path prefixes or extensions in MTEB
        # but pure IDs in the file, or vice versa.
        # TheoremQA_maxku/basic-electronics-2-1.json vs basic-electronics-2-1
        # But to be safe for MTEB which expects the full ID, we store multiple versions
        # or we just load it as is, and let a wrapper handle it.
        # However, MTEB directly uses `self.previous_results[qid]` internally.
        cleaned[str(qid)] = docs
    return cleaned

class RobustResultsWrapper(dict):
    def __init__(self, data):
        super().__init__(data)
        
    def __getitem__(self, key):
        if key in self:
            return super().__getitem__(key)
        # Fallback 1: Try adding/removing .json
        if f"{key}.json" in self:
            return super().__getitem__(f"{key}.json")
        if str(key).endswith(".json") and str(key)[:-5] in self:
            return super().__getitem__(str(key)[:-5])
        
        # Fallback 2: Try ignoring prefix paths (e.g. TheoremQA_maxku/...)
        short_key = str(key).split("/")[-1]
        if short_key in self:
            return super().__getitem__(short_key)
        if short_key.endswith(".json") and short_key[:-5] in self:
            return super().__getitem__(short_key[:-5])
            
        # Fallback 3: Return dummy document to prevent MTEB from crashing the whole pipeline
        # (This avoids IndexError / KeyError on evaluating abstention)
        logger.warning(f"Could not find candidates for QID: {key}. Returning dummy candidate.")
        return {"dummy_doc": -10000.0, "dummy_doc2": -10001.0}

def resolve_previous_results(dataset_name: str, subtask: str | None, run_files_dir: str):
    if dataset_name == "BrightRetrieval" and subtask:
        p = os.path.join(run_files_dir, f"{subtask}_bm25_long_False", "score.json")
        return p if os.path.exists(p) else None, ["standard"]
    
    if dataset_name in {"mFollowIRCrossLingual", "mFollowIR"} and subtask:
        p = os.path.join(run_files_dir, f"{dataset_name}_{subtask}_predictions.json")
        return p if os.path.exists(p) else None, None

    # Map back to BEIR names for rank1 run files if needed
    beir_mapping = {
        "TRECCOVID": "trec-covid",
        "FiQA2018": "fiqa",
        "Touche2020": "webis-touche2020",
        "QuoraRetrieval": "quora",
        "DBPedia": "dbpedia-entity",
        "ClimateFEVER": "climate-fever",
        "NQ": "nq",
        "SCIDOCS": "scidocs",
        "SciFact": "scifact",
        "NFCorpus": "nfcorpus",
        "ArguAna": "arguana"
    }

    # Try multiple common patterns for BEIR-like datasets
    base_names = [dataset_name]
    if dataset_name in beir_mapping:
        base_names.append(beir_mapping[dataset_name])
    
    patterns = []
    for base in base_names:
        patterns.extend([
            os.path.join(run_files_dir, f"{base}_default_predictions.json"),
            os.path.join(run_files_dir, f"{base}_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_default_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_predictions.json"),
        ])
    
    # remove duplicates
    patterns = list(dict.fromkeys(patterns))
    
    for p in patterns:
        if os.path.exists(p):
            return p, ["test" if "Quora" not in dataset_name else "dev"]

    return None, None


def run_evaluation(
    dataset_name: str,
    subtask: str | None,
    model_name: str,
    num_gpus: int,
    skip_prompt: bool,
    mode: str,
    run_files_dir: str,
    previous_results: str | None,
    output_root: str,
):
    tasks = mteb.get_tasks(tasks=[dataset_name])
    evaluation = MTEB(tasks=tasks)

    auto_previous_results, eval_splits = resolve_previous_results(dataset_name, subtask, run_files_dir)
    if previous_results is None:
        previous_results = auto_previous_results
    if previous_results is not None:
        assert validate_json(previous_results), f"Invalid previous_results JSON: {previous_results}"
    else:
        raise FileNotFoundError(
            "No retrieval results found. "
            "Provide --previous_results explicitly, or place BM25 files under --run_files_dir."
        )
    logger.info("previous_results: %s", previous_results)
    
    # Load and wrap previous_results to handle BrightRetrieval edge cases
    # We monkey-patch DenseRetrievalExactSearch to return our wrapper
    # because MTEB expects previous_results to be a file path string.
    from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch
    
    if not hasattr(DenseRetrievalExactSearch, "_original_load_results_file"):
        DenseRetrievalExactSearch._original_load_results_file = DenseRetrievalExactSearch.load_results_file
        
        def robust_load_results_file(self):
            # load the results using our custom logic, which cleans the file
            # instead of using original_load which strictly uses json.load
            cleaned_data = load_and_clean_previous_results(self.previous_results)
            return RobustResultsWrapper(cleaned_data)
            
        DenseRetrievalExactSearch.load_results_file = robust_load_results_file

    prompt = get_prompt(dataset_name, subtask)
    if skip_prompt:
        prompt = None
    logger.info("dataset prompt enabled: %s", prompt is not None)

    model = DirectPointwiseReranker(
        model_name_or_path=model_name.strip(),
        num_gpus=num_gpus,
        mode=mode,
        dataset_prompt=prompt,
    )

    safe_model = model_name.replace("/", "_")
    subtask_name = subtask if subtask else "default"
    output_dir = os.path.join(output_root, safe_model, f"{mode}_{dataset_name}_{subtask_name}")
    logger.info("output_dir: %s", output_dir)

    evaluation.run(
        model,
        save_predictions=True,
        encode_kwargs={"batch_size": 999999 if "point" in model_name.lower() else 32},
        output_folder=output_dir,
        previous_results=previous_results,
        eval_subsets=[subtask] if (previous_results and subtask is not None) else None,
        eval_splits=eval_splits,
        top_k=100,
    )
    
    # Save performance metrics
    if hasattr(model, "total_inference_time") and hasattr(model, "total_samples_processed"):
        metrics = {
            "total_inference_time_seconds": model.total_inference_time,
            "total_samples_processed": model.total_samples_processed,
            "avg_time_per_sample_seconds": model.total_inference_time / max(1, model.total_samples_processed)
        }
        metrics_path = os.path.join(output_dir, "performance_metrics.json")
        with open(metrics_path, "w") as f:
            import json
            json.dump(metrics, f, indent=4)
        logger.info(f"Saved performance metrics to {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Direct-Rank pointwise reranker on MTEB")
    parser.add_argument("-d", "--dataset", required=True, help="MTEB dataset name")
    parser.add_argument("-s", "--subtask", default="default", help="MTEB subtask name")
    parser.add_argument("-m", "--model_name", default="Lux1997/Direct-Point-4B", help="Model name/path")
    parser.add_argument("-n", "--num_gpus", type=int, default=8, help="Number of GPUs")
    parser.add_argument("--mode", choices=["cot", "non_cot"], default="non_cot", help="Pointwise inference mode")
    parser.add_argument("-p", "--skip_prompt", action="store_true", help="Skip dataset-specific prompt")
    parser.add_argument("--run_files_dir", default="rank1-run-files", help="Directory of first-stage retrieval files")
    parser.add_argument("--previous_results", default=None, help="Path to a retrieval json file (overrides auto resolve)")
    parser.add_argument("--output_root", default="results", help="Output directory root")
    args = parser.parse_args()

    subtask = args.subtask.strip() if args.subtask is not None else None
    if subtask == "default":
        subtask = None

    run_evaluation(
        dataset_name=args.dataset.strip(),
        subtask=subtask,
        model_name=args.model_name.strip(),
        num_gpus=args.num_gpus,
        skip_prompt=args.skip_prompt,
        mode=args.mode,
        run_files_dir=args.run_files_dir,
        previous_results=args.previous_results,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    set_runtime_env()
    main()
