#!/usr/bin/env python3
import os
import sys

# MUST BE SET BEFORE IMPORTING TORCH/VLLM TO PREVENT CUDA FORK ERRORS
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

import json
import argparse
import logging
from tempfile import NamedTemporaryFile

import mteb
from mteb import MTEB

# Ensure we can import from benchmark2 (parent dir) and Pointwise (current dir)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(current_dir)

from prepare_eval_data_mteb import TRECDL2019, TRECDL2020
from direct_pointwise import DirectPointwiseReranker, set_runtime_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_qrels_previous_results(task) -> str:
    """
    Extract relevant_docs (qrels) from the MTEB task and save them
    as a JSON file to serve as the 'previous_results' for candidate generation.
    """
    if not hasattr(task, "relevant_docs"):
        raise ValueError("Task does not have relevant_docs to use as candidates.")
    
    qrels_data = task.relevant_docs.get("test", task.relevant_docs.get("default", {}).get("test", {}))
    
    # MTEB previous_results format expects {"qid": {"did": score, ...}, ...}
    previous_results_dict = {}
    for qid, docs in qrels_data.items():
        previous_results_dict[str(qid)] = {str(did): 1.0 for did in docs.keys()}
        
    temp_file = NamedTemporaryFile(delete=False, suffix=".json", mode='w', encoding='utf-8')
    json.dump(previous_results_dict, temp_file)
    temp_file.close()
    
    return temp_file.name

def main():
    parser = argparse.ArgumentParser(description="Evaluate DL on Pointwise model using Qrels")
    parser.add_argument("--dataset", required=True, choices=["dl19", "dl20"], help="DL dataset (dl19 or dl20)")
    parser.add_argument("--model_name", required=True, help="Model name or path (e.g., Lux1997/Direct-Point-4B)")
    parser.add_argument("--mode", choices=["cot", "non_cot"], default="non_cot", help="Pointwise inference mode")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--output_root", default="results", help="Output directory root")
    args = parser.parse_args()

    set_runtime_env()

    # 1. Load the custom MTEB DL task
    logger.info(f"[*] Loading MTEB Task for {args.dataset}...")
    task = TRECDL2019() if args.dataset == "dl19" else TRECDL2020()
    task.load_data(eval_splits=["test"])

    # 2. Extract Qrels as candidates (since user wants to rank exactly the answers)
    logger.info("[*] Extracting candidates directly from Qrels...")
    qrels_json_path = create_qrels_previous_results(task)
    logger.info(f"[*] Created temporary previous_results at {qrels_json_path}")

    # 3. Instantiate Pointwise Reranker
    # We do not use skip_prompt/dataset_prompt here because DL has a generic prompt 
    # "Given a web search query, retrieve relevant passages that answer the query" defined inside the custom class.
    model = DirectPointwiseReranker(
        model_name_or_path=args.model_name.strip(),
        num_gpus=args.num_gpus,
        mode=args.mode,
        dataset_prompt=None, # Usually None for generic ranking unless you have a specific one
    )

    safe_model = args.model_name.replace("/", "_")
    output_dir = os.path.join(args.output_root, safe_model, f"{args.mode}_{args.dataset}_qrels")
    logger.info(f"output_dir: {output_dir}")

    # 4. Run Evaluation
    evaluation = MTEB(tasks=[task])
    evaluation.run(
        model,
        save_predictions=True,
        encode_kwargs={"batch_size": 999999}, # standard in point scripts
        output_folder=output_dir,
        previous_results=qrels_json_path,
        eval_splits=["test"],
        top_k=100,
    )

    # 5. Save performance metrics
    if hasattr(model, "total_inference_time") and hasattr(model, "total_samples_processed"):
        metrics = {
            "total_inference_time_seconds": model.total_inference_time,
            "total_samples_processed": model.total_samples_processed,
            "avg_time_per_sample_seconds": model.total_inference_time / max(1, model.total_samples_processed)
        }
        metrics_path = os.path.join(output_dir, "performance_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Saved performance metrics to {metrics_path}")

    # Clean up temp file
    if os.path.exists(qrels_json_path):
        os.remove(qrels_json_path)

if __name__ == "__main__":
    main()
