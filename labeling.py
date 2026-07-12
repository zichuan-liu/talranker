# Requires vllm>=0.8.5
import os
from datasets import load_dataset, Dataset
import json
import time
from typing import Dict, Any, List
import torch
import math
import argparse
import gc
import toml
import re
import numpy as np
from tqdm import tqdm
from vllm.inputs.data import TokensPrompt
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel

from utils.tools import get_adapter_path, get_model, deal_example, select_suffix, read_jsonl, str2bool
from utils.model_builder import build_tokenizer
from utils.scoring import *

# python labeling.py -m /root/v310 -r pointwise -p _v2 -c 1024 -t 0.7 -tk True -rollout 3 -e sbs_eval -bs 5000
# python labeling.py -m /root/rankingllm/checkpoints/Qwen/Qwen3-32B/SFT-reasonwise-new_human_eval-ce -r reasonwise -p _v2 -c 1024 -t 0 -e sbs_eval -bs 5000

if __name__ == '__main__':
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    os.environ['NCCL_DEBUG'] = 'WARN'
    number_of_gpu = torch.cuda.device_count()

    parser = argparse.ArgumentParser(description='Output Rank Argparse')
    parser.add_argument('--model','-m', type=str, default = "Qwen/Qwen3-8B")
    parser.add_argument('--file_path','-e', type=str, default = "coverage_plus")
    parser.add_argument('--suffix_name','-n', type=str, default = "scored", help="a suffix name of output results")
    parser.add_argument('--base_dir','-d', type=str, default = "./datasets/")
    parser.add_argument('--rank_type','-r', type=str, default = "pointwise", help="the model training method, pointwise or setwise")
    parser.add_argument('--prompt','-p', type=str, default = "_v2", help="what's version of prompt, e.g. _v2")
    parser.add_argument('--body_key','-b', type=str, default = "passage")
    parser.add_argument('--max_length','-l', type=int, default=8192, help="prompt max token len")
    parser.add_argument('--completion_length','-c', type=int, default=5, help="completion max token len")
    parser.add_argument('--batch_size', '-bs', type=int, default=10000, help="Batch size for reading data from file")
    parser.add_argument('--query_features','-qf', type=str, default = "")
    parser.add_argument('--docs_features','-df', type=str, default = "")
    parser.add_argument('--temperature','-t', type=float, default = 0)
    parser.add_argument('--thinking','-tk', type=str2bool, default=False)
    parser.add_argument('--rollout','-rollout', type=int, default=1)
    args = parser.parse_args()

    output_model_dir, file_path, suffix_name, max_length = args.model, args.file_path, args.suffix_name, args.max_length
    max_length=max_length+args.completion_length

    is_save_s3,is_file_s3,is_model_s3=False,False,False
    full_filename = os.path.basename(args.file_path)
    output_file = os.path.splitext(full_filename)[0] + ".jsonl." + suffix_name
    query_features = args.query_features.split(',')
    docs_features = args.docs_features.split(',')

    if "s3://" in args.base_dir or "conductor://" in args.base_dir:
        is_save_s3=True
    else:
        output_file = args.base_dir+output_file
    if "s3://" in args.file_path or "conductor://" in args.file_path:
        is_file_s3 = True
        file_path = "my_temp_file.jsonl"
        print("download",args.file_path)
        os.system(f'conductor s3 cp {args.file_path} {file_path} > /dev/null 2>&1')
    elif ".jsonl" in args.file_path:
        file_path=args.file_path
    else:
        file_path=args.base_dir+file_path+".jsonl"
    if "s3://" in args.model or "conductor://" in args.model:
        is_model_s3=True
        output_model_dir = "my_temp_model_dir/"
        os.system(f'conductor s3 cp {args.model} {output_model_dir} --recursive > /dev/null 2>&1')
    try:
        prompt = toml.load(f'./prompts/prompt_{args.rank_type}{args.prompt}.toml')
    except:
        prompt = toml.load(f'../prompts/prompt_{args.rank_type}{args.prompt}.toml')

    if "checkpoints" in args.model:
        model, tokenizer = get_model(get_adapter_path(output_model_dir))
        model.save_pretrained(output_model_dir)
        tokenizer.save_pretrained(output_model_dir)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
    tokenizer = build_tokenizer(output_model_dir)
    suffix = select_suffix(output_model_dir, args.thinking)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
    suffix_anwser = tokenizer.encode("</answer>", add_special_tokens=False)
    destroy_model_parallel = None

    true_token = tokenizer("yes", add_special_tokens=False).input_ids[0]
    false_token = tokenizer("no", add_special_tokens=False).input_ids[0]
    using_tokens=[true_token,false_token]
    # using_tokens = []#
    # if args.rank_type=="reasonwise":
    #     for i in range(4):
    #         using_tokens.append(tokenizer(str(i), add_special_tokens=False).input_ids[0])

    model = LLM(model=output_model_dir, tensor_parallel_size=number_of_gpu, max_model_len=max_length, enable_prefix_caching=True, gpu_memory_utilization=0.7, logprobs_mode="processed_logits") #https://github.com/vllm-project/vllm/issues/185
    sampling_params = SamplingParams(temperature=args.temperature, top_p=1, logprobs=20, n=args.rollout,
        max_tokens=1 if args.rank_type!="reasonwise" and not args.thinking else args.completion_length,
        # allowed_token_ids=[true_token, false_token],
    )

    print("load eval data:", file_path)
    final_dataset = read_jsonl(file_path) 
    total_records = len(final_dataset)
    fields_to_keep = final_dataset.column_names
    print("the data len:", total_records)
    
    num_batches = math.ceil(total_records / args.batch_size)

    with open(output_file, 'w', encoding='utf-8') as outfile:
        first_batch = True
        # `args.batch_size` controls how many records are read from the file at once
        for batch in tqdm(final_dataset.iter(batch_size=args.batch_size), total=num_batches, desc="Processing Batches"):
            num_in_batch = len(batch[fields_to_keep[0]])
            lines= []
            messages=[]
            for i in range(num_in_batch):
                example = {field: batch[field][i] for field in fields_to_keep}
                example = deal_example(example, prompt, args.body_key, query_features, docs_features)
                messages.append(example["prompt"])
                lines.append(example)
            
            # --- Conditional Inference ---
            inputs = process_inputs_vllm(messages, max_length - len(suffix_tokens) - args.completion_length, suffix_tokens, tokenizer)

            if first_batch:
                print("\n" + "="*50)
                print("DEBUG: FIRST MODEL INPUT EXAMPLE (RAW STRING)")
                print("="*50)
                # Decode the first input tokens and print its repr() to see \n explicitly
                # vLLM's TokensPrompt is a TypedDict in newer versions, so we use dictionary access
                print(repr(tokenizer.decode(inputs[0]["prompt_token_ids"])))
                print("="*50 + "\n")
                first_batch = False

            start_time = time.time()
            if args.rank_type!="reasonwise":
                scores, text_tuple = compute_logits_vllm(model, inputs, sampling_params, true_token, false_token, think=args.thinking) 
            else:
                scores, text_tuple = compute_reason_vllm(model, inputs, sampling_params, using_tokens, suffix_anwser, think=args.thinking) 
            batch_duration = time.time() - start_time
            avg_inference_time = batch_duration / max(1, len(lines))

            lines_to_write = []
            for i, l in enumerate(lines):
                lines[i]["_inference_time"] = avg_inference_time
                lines[i][f"{args.rank_type}_score"] = float(scores[i])
                if text_tuple and len(text_tuple)>0:
                    lines[i][f"{args.rank_type}_reason"] = text_tuple[i][0]
                    lines[i][f"{args.rank_type}_ans"] = text_tuple[i][1]
                del lines[i]["prompt"]
                lines_to_write.append(json.dumps(lines[i], ensure_ascii=False))
            outfile.write('\n'.join(lines_to_write) + '\n')

    print("Save files to:", output_file)
    if is_save_s3:
        os.system(f'conductor s3 cp {output_file} {args.base_dir+output_file} > /dev/null 2>&1')
    if is_file_s3:
        os.system(f'rm {file_path}')
    if is_model_s3:
        os.system(f'rm -rf {output_model_dir}')

