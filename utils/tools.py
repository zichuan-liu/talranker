import os
import re
import random
from collections import defaultdict
from tqdm import tqdm
import json
import pandas as pd
import csv
import argparse
from pathlib import Path
from urllib.parse import urlparse
from collections import Counter
import hashlib
import ast

def deal_example(example, prompt, body_key, query_features=None, docs_features=None):
    query = example['query']
    
    query_feature = ""
    if query_features:
        for key in query_features:
            val = example.get(key)
            if val:
                query_feature += f"\n<{key.replace('_', ' ').title()}>: {val}"

    docs_text_parts = []
    
    for key in ['title']: #, 'url' !!!!!!!!
        val = example.get(key)
        if val:
            docs_text_parts.append(f"<{key.title()}>: {val}")
    
    if docs_features:
        for key in docs_features:
            if key in ['title', 'url', body_key, 'body'] or not key:
                continue
            val = example.get(key)
            if val:
                formatted_key = key.replace('_', ' ').title()
                docs_text_parts.append(f"<{formatted_key}>: {val}")
    
    body_val = example.get(body_key) if body_key else None
    if body_val:
        docs_text_parts.append(f"<Body>: {body_val}")
        
    docs_text = "\n".join(docs_text_parts)
    
    # 3. 构造 Prompt
    example['prompt'] = [
        {'role': 'system', 'content': prompt['prompt_system']},
        {'role': 'user', 'content': prompt['prompt_user'].format(
            query=query, 
            query_feature=query_feature, 
            docs=docs_text
        )},
    ]
    return example


def clean_url(url):
     if url == "":
         return url
     url_detail = urlparse(url)
     return url_detail.netloc if url_detail.netloc else ""

def select_suffix(model_name, thinking=False):
    # suffix=""
    # if thinking:
    #     return "<|im_start|>assistant\n<think>"

    # if "-A3B-Instruct" in model_name or "-A22B-Instruct" in model_name:
    #     suffix = "<|im_start|>assistant\n"
    # elif "-A3B-Thinking" in model_name or "-A22B-Thinking" in model_name:
    #     suffix = "<|im_start|>assistant\n<think>\n\n"
    # else:
    #     suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    # return suffix

    if thinking:
        return "<|im_start|>assistant\n<think>\n\n</think>\n\n<reasoning>\n"
    else:
        return "<|im_start|>assistant\n<think>\n\n</think>\n\n<reasoning>\n\n</reasoning>\n<answer>\n"

def majority_voting(votes, quality_rank):
    if isinstance(votes, str):
        votes = ast.literal_eval(votes)

    votes = [v for v in votes if v is not None]
    if not votes:
        return None
    vote_counts = Counter(votes)
    max_count = max(vote_counts.values())
    candidates = [item for item, count in vote_counts.items() if count == max_count]
    if len(candidates) == 1:
        return quality_rank[candidates[0]]
    best_candidate = max(candidates, key=lambda x: quality_rank.get(x, 0))
    return quality_rank[best_candidate]

def mean_voting(votes, quality_rank):
    if isinstance(votes, str):
        votes = ast.literal_eval(votes)
    numerical_votes= [quality_rank.get(x) for x in votes]
    if not numerical_votes:
        return None
    average_score = sum(numerical_votes) / len(numerical_votes)
    return average_score

def resolve_rank_ties_randomly(pr_scores: list, ranks: list) -> list:
    if len(pr_scores) != len(ranks):
        raise ValueError("Input lists pr_scores and ranks must have the same length.")

    score_to_indices = defaultdict(list)
    for index, score in enumerate(pr_scores):
        score_to_indices[score].append(index)

    new_ranks = ranks[:]

    for score, indices in score_to_indices.items():
        if len(indices) > 1:
            tie_ranks = [ranks[i] for i in indices]
            random.shuffle(tie_ranks)

            for i, original_index in enumerate(indices):
                new_ranks[original_index] = tie_ranks[i]
    return new_ranks

def str2bool(v):
    if v==None or v=="None":
        return None
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def read_jsonl(input_path, grouped=False, is_ds=True):
    from datasets import load_dataset, Dataset
    try:
        final_dataset = load_dataset('json', data_files=input_path, split="train", num_proc=24)
    except:
        final_dataset=[]
        with open(input_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    final_dataset.append(record)
                except json.JSONDecodeError:
                    continue
        if is_ds:
            final_dataset = Dataset.from_list(final_dataset)
    if grouped:
        try:
            queries = defaultdict(list)
            for item in tqdm(final_dataset):
                queries[item['query']].append(item)
            return dict(queries)
        except FileNotFoundError:
            print(f"Error: The file '{input_path}' was not found.")
            return {}
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            return {}
    return final_dataset

def save_jsonl(data_list, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        for item in data_list:
            json_record = json.dumps(item, ensure_ascii=False)
            f.write(json_record + '\n')

def make_key(query, url, title):
    s = query + url + title
    return hashlib.md5(s.encode('utf-8')).hexdigest()


def merge_jsonl_from_task_dirs(
    main_dir_path: str, 
    output_filename: str = "merged_output.jsonl"
) -> None:
    """
    Scans a directory for subdirectories named 'task-*', finds all '.jsonl' 
    files within them, and merges their content into a single .jsonl file 
    in the main directory.

    Args:
        main_dir_path (str): The path to the main directory containing 'task-*' subfolders.
        output_filename (str, optional): The name for the merged output file. 
                                         Defaults to "merged_output.jsonl".
    """
    main_dir = Path(main_dir_path)

    # 1. Validate that the main directory exists.
    if not main_dir.is_dir():
        print(f"Error: The directory '{main_dir_path}' does not exist.")
        return

    output_file_path = main_dir / output_filename
    total_files_processed = 0

    main_dir = main_dir / "raw"
    
    print("Starting the merge process...")
    print(f"Output will be saved to: {output_file_path}")
# 2. Open the output file in write mode.
    try:
        with open(output_file_path, 'w', encoding='utf-8') as outfile:
            # 3. Find all subdirectories starting with 'task-' and sort them for consistent order.
            task_dirs = sorted([d for d in main_dir.iterdir() if d.is_dir() and d.name.startswith('task-')])

            if not task_dirs:
                print(f"Warning: No directories matching the 'task-*' pattern were found in '{main_dir_path}'.")

            for task_dir in task_dirs:
                print(f"\nProcessing directory: {task_dir.name}")
                
                # 4. Find all .jsonl files within the current task directory, and sort them.
                jsonl_files = sorted(list(task_dir.glob('*.jsonl')))
                
                if not jsonl_files:
                    print(f"  -> No .jsonl files found in {task_dir.name}.")
                    continue

                for jsonl_file in jsonl_files:
                    print(f"  -> Merging file: {jsonl_file.name}")
                    # 5. Read each source file line-by-line and write to the output file.
                    # This is memory-efficient as it doesn't load entire files at once.
                    with open(jsonl_file, 'r', encoding='utf-8') as infile:
                        for line in infile:
                            # Ensure each line is properly terminated with a newline character.
                            outfile.write(line.strip() + '\n')
                    total_files_processed += 1
    
    except IOError as e:
        print(f"An error occurred while writing to the file: {e}")
        return

    # 6. Provide a final report.
    if total_files_processed > 0:
        print(f"\n✅ Merge complete!")
        print(f"A total of {total_files_processed} files were processed.")
        print(f"Result saved to: {output_file_path}")
    else:
        print(f"\n⚠️ Process finished, but no .jsonl files were found to merge.")
        # Clean up the empty output file if nothing was written to it.
        if output_file_path.exists():
            os.remove(output_file_path)


def add_suffix_to_path(file_path: str, suffix="_suffix") -> str:
    dir_path = os.path.dirname(file_path)
    file_name = os.path.basename(file_path)
    name_without_ext, ext = os.path.splitext(file_name)
    new_name = f"{name_without_ext}{suffix}{ext}"
    new_file_path = os.path.join(dir_path, new_name)
    return new_file_path

def get_adapter_path(output_dir):
    final_adapter_path = os.path.join(output_dir, "adapter_model.safetensors")
    if os.path.exists(final_adapter_path):
        adapter_path = output_dir
    else:
        # List all subdirectories
        all_subdirs = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
        # Filter for directories that match the "checkpoint-xxx" pattern
        checkpoint_dirs = [d for d in all_subdirs if re.match(r"^checkpoint-\d+$", d)]
        if not checkpoint_dirs:
            return output_dir
        # Find the checkpoint with the highest step number
        latest_checkpoint_dir = max(checkpoint_dirs, key=lambda d: int(re.search(r'-(\d+)$', d).group(1)))
        adapter_path = os.path.join(output_dir, latest_checkpoint_dir)
    return adapter_path

def get_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    peft_marker = os.path.join(model_path, "adapter_model.safetensors")
    find_all_weight = os.path.join(model_path, "state_dict.pt")
    if os.path.exists(peft_marker):
        from peft import PeftModel, PeftConfig
        print("Load PEFT adapter:", model_path)
        cfg = PeftConfig.from_pretrained(model_path)
        base = AutoModelForCausalLM.from_pretrained(cfg.base_model_name_or_path, device_map='auto', trust_remote_code=True)
        model = PeftModel.from_pretrained(base, model_path).merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_name_or_path, trust_remote_code=True)
    else:
        if os.path.exists(find_all_weight):
            from peft import LoraConfig, get_peft_model
            from utils.model_builder import get_lora_config
            print("Load noHF saved model:", model_path)
            state_dict = torch.load(find_all_weight, map_location='cpu')
            path_obj = Path(find_all_weight).parts[1:3]
            model_path = "/".join(path_obj)
            lora_config = get_lora_config(model_path)
            model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto', trust_remote_code=True)
            model = get_peft_model(model, lora_config)
            model.load_state_dict(state_dict)
            model = model.merge_and_unload()
        else:
            print("Load full HF model:", model_path)
            model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto', trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return model, tokenizer
