"""
Stateful Multi-hop Labeling Script

This script combines high-throughput vLLM scoring (like labeling.py) with 
Agentic tool-use logic (like labeling_rerank.py). It is designed to be run 
multiple times (multi-pass) over the same dataset. 

On each run:
1. It skips samples that are already marked as "_status": "finished".
2. For unfinished samples, it runs one "hop" of inference.
3. If the model outputs </answer>, it extracts the score from logits, marks 
   the sample as "finished", and saves the score.
4. If the model outputs a <tool_call>, it executes the search, appends the 
   <tool_response> to the prompt, and pauses the sample (ready for the next run).
"""
import os
import json
import argparse
import toml
import re
import math
import time
from tqdm import tqdm
from time import strftime, gmtime
import gc
from utils.tools import get_adapter_path, get_model
from vllm import LLM, SamplingParams
import transformers
from utils.tools import read_jsonl, str2bool, deal_example
from utils.search_tools import parse_queries, extract_answer, join_docs_to_string, SEARCH_TOOLS
from trainers.rerank_trainer import execute_searches
from utils.scoring import get_score_from_vllm_output

def load_templates(template_path):
    try:
        return toml.load(template_path)
    except Exception as e:
        print(f"Failed to load template {template_path}: {e}")
        return {}

def extract_query(text):
    # 简单的 fallback 提取 query
    return text.strip()

def main():
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    
    parser = argparse.ArgumentParser(description='Stateful Multi-hop Labeling Script')
    parser.add_argument('--model', '-m', type=str, required=True, help="Path to vLLM model")
    parser.add_argument('--input_file', '-i', type=str, required=True, help="Input JSONL file (can be the intermediate state file)")
    parser.add_argument('--output_file', '-o', type=str, required=True, help="Output JSONL file to save the state")
    parser.add_argument('--prompt_template', '-p', type=str, default="./prompts/prompt_searchwise_v2.toml")
    parser.add_argument('--batch_size', '-bs', type=int, default=10000, help="Batch size for inference")
    parser.add_argument('--max_hops', '-mh', type=int, default=3, help="Maximum number of tool hops before forcing a finish")
    parser.add_argument('--max_length', '-l', type=int, default=8192, help="Max model context length")
    parser.add_argument('--max_response', '-c', type=int, default=1024, help="Max new tokens per generation")
    parser.add_argument('--doc_features', '-df', type=str, default="title,passage")
    parser.add_argument('--query_features', '-qf', type=str, default="")
    parser.add_argument('--thinking', '-tk', type=str2bool, default=False)
    parser.add_argument('--num_docs_per_search', '-nd', type=int, default=3)
    parser.add_argument('--rank_type', '-r', type=str, default="searchwise", help="Rank type for score key mapping (e.g. searchwise)")
    args = parser.parse_args()

    # 1. Load Data
    print(f"Loading data from {args.input_file}")
    dataset = read_jsonl(args.input_file, grouped=False)
    
    # 2. Open output file and write already finished items first
    finished_count=0
    print(f"Writing already finished records to {args.output_file}...")
    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        for doc in dataset:
            if doc.get("_status", "init") == "finished":
                finished_count+=1
                out_f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    
    # 3. Filter unfinished indices for processing
    unfinished_indices = [
        i for i, doc in enumerate(dataset) 
        if doc.get("_status", "init") in ["init", "ready_for_hop"]
    ]
    
    print(f"Total records: {len(dataset)}")
    print(f"Finished records: {len(dataset) - len(unfinished_indices)}")
    print(f"Unfinished records to process in this run: {len(unfinished_indices)}")
    
    if len(unfinished_indices) == 0:
        print("All records are already finished. Exiting.")
        return

    # 4. Load Model and Tokenizer
    print(f"Loading vLLM model: {args.model}")
    import torch
    number_of_gpu = torch.cuda.device_count()
    output_model_dir = args.model
    if "checkpoints" in args.model:
        print(f"Detected checkpoint directory. Merging LoRA weights for vLLM...")
        model, tokenizer_tmp = get_model(get_adapter_path(output_model_dir))
        model.save_pretrained(output_model_dir)
        tokenizer_tmp.save_pretrained(output_model_dir)
        del model
        del tokenizer_tmp
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    llm = LLM(
        model=output_model_dir, 
        tensor_parallel_size=number_of_gpu, 
        max_model_len=args.max_length,  # 确保有足够的上下文处理 multi-hop
        enable_prefix_caching=True, 
        gpu_memory_utilization=0.8,
        trust_remote_code=True,
        disable_custom_all_reduce=True, # 禁用报错的 C++ 自定义通讯内核
        enforce_eager=True, # 强制使用 Eager 模式，关闭 CUDA Graphs 防止内存越界错误
        logprobs_mode="processed_logits"
    )
    tokenizer = llm.get_tokenizer()
    
    templates = load_templates(args.prompt_template)
    
    # 准备 Token IDs
    true_token = tokenizer.encode("yes", add_special_tokens=False)[0]
    false_token = tokenizer.encode("no", add_special_tokens=False)[0]
    answer_tag_ids = tokenizer.encode("</answer>", add_special_tokens=False)

    stop_strings = ["</answer>", "</tool_call>"]
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_response,
        stop=stop_strings,
        skip_special_tokens=False,
        logprobs=20  # 需要 logprobs 来计算分数
    )
    
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

    # 4. Prepare batch and execute 1 HOP
    # 为了防止 OOM，我们可以对 unfinished 的数据分块处理
    pbar = tqdm(range(0, len(unfinished_indices), args.batch_size), desc="Processing Batches (1 Hop)")
    first_batch = True

    for start_idx in pbar:
        batch_indices = unfinished_indices[start_idx : start_idx + args.batch_size]
        batch_docs = [dataset[i] for i in batch_indices]
        
        prompts = []
        for doc in batch_docs:
            status = doc.get("_status", "init")
            
            # 初始化新的 record
            if status == "init":
                # 兼容类似 labeling.py 的输入格式
                query_features = args.query_features.split(',') if args.query_features else []
                docs_features = args.doc_features.split(',')
                
                # 调用与 labeling.py 完全一致的 deal_example 方法
                example_processed = deal_example(doc, templates, "passage", query_features, docs_features)
                
                # deal_example 会返回处理好的 "prompt"，这里我们把其内部包含的 ChatTemplate 拿出来
                prompt_str = example_processed["prompt"]
                
                if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                    prompt_ids = tokenizer.apply_chat_template(prompt_str, tools=SEARCH_TOOLS, add_generation_prompt=False, tokenize=True)
                    prompt_str = tokenizer.decode(prompt_ids)
                else:
                    sys_prompt = next((msg["content"] for msg in prompt_str if msg["role"] == "system"), "")
                    usr_prompt = next((msg["content"] for msg in prompt_str if msg["role"] == "user"), "")
                    prompt_str = f"Tools schema:{json.dumps(SEARCH_TOOLS, indent=2)}\n{sys_prompt}\n\n{usr_prompt}\n"

                # 类似 process_inputs_vllm 的逻辑：先将前面的 prompt tokenize 截断，再拼上 suffix
                if not args.thinking:
                    suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n<reasoning>\n\n</reasoning>\n"
                else:
                    suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n<reasoning>\n"
                
                suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
                max_init_len = args.max_length - args.max_response - len(suffix_ids) - 10
                
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                if len(prompt_ids) > max_init_len:
                    prompt_ids = prompt_ids[:max_init_len]
                    prompt_str = tokenizer.decode(prompt_ids)
                
                prompt_str += suffix
                
                doc["_current_prompt"] = prompt_str
                doc["_hop_count"] = 0
                doc["_sub_queries"] = []
                doc["_golden_urls"] = []
                doc["_inference_time"] = 0.0
            
            prompts.append(doc["_current_prompt"])

        from vllm.inputs.data import TokensPrompt
        
        vllm_inputs = []
        
        for p in prompts:
            prompt_ids = tokenizer.encode(p, add_special_tokens=False)
            # 安全兜底，理论上经过 init 和 tool_response 的截断不该超长
            if len(prompt_ids) > args.max_length - args.max_response:
                prompt_ids = prompt_ids[:args.max_length - args.max_response]
            vllm_inputs.append(TokensPrompt(prompt_token_ids=prompt_ids))

        if first_batch:
            print("\n" + "="*50)
            print("DEBUG: FIRST MODEL INPUT EXAMPLE (RAW STRING)")
            print("="*50)
            print(repr(tokenizer.decode(vllm_inputs[0]["prompt_token_ids"])))
            print("="*50 + "\n")
            first_batch = False

        # ====== 运行 VLLM 推理 ======
        start_time = time.time()
        outputs = llm.generate(vllm_inputs, sampling_params, use_tqdm=False)
        batch_duration = time.time() - start_time
        
        searches_to_run = []
        
        # ====== 处理输出 ======
        for j, output in enumerate(outputs):
            doc = batch_docs[j]
            
            # 计算单条样本本轮推理时间
            hop_time = 0.0
            if hasattr(output, 'metrics') and output.metrics is not None:
                m = output.metrics
                if getattr(m, 'finished_time', None) and getattr(m, 'arrival_time', None):
                    hop_time = m.finished_time - m.arrival_time
            if hop_time <= 0:
                # 兼容旧版本 vLLM，如果无法提取 metrics，使用整个 batch 的平均耗时
                hop_time = batch_duration / len(batch_docs)
            doc["_inference_time"] = doc.get("_inference_time", 0.0) + hop_time
            generated_text = output.outputs[0].text
            stop_reason = output.outputs[0].stop_reason
            finish_reason = output.outputs[0].finish_reason
            
            # 补全被 tokenizer 吞掉的 stop 标签
            if stop_reason == "</answer>" and "</answer>" not in generated_text:
                generated_text += "</answer>"
            elif stop_reason == "</tool_call>" and "</tool_call>" not in generated_text:
                generated_text += "</tool_call>"

            doc["_current_prompt"] += generated_text
            doc["_generated_text"] = generated_text

            # 判断逻辑
            if "</answer>" in generated_text:
                doc["_status"] = "finished"
                doc["_llm_answer"] = extract_answer(doc["_current_prompt"])
                try:
                    score = get_score_from_vllm_output(output, answer_tag_ids, true_token, false_token)
                    doc[f"{args.rank_type}_score"] = float(score)
                except Exception as e:
                    doc[f"{args.rank_type}_score"] = -1.0
                    print(f"Error calculating score: {e}")
                
            else:
                m = pat.search(generated_text)
                if m:
                    # 发现 Tool Call
                    engine, parsed_qs = parse_queries(m.group(1))
                    if isinstance(parsed_qs, list) and len(parsed_qs) == 0:
                        parsed_qs.append(doc.get("query", ""))
                        
                    parsed_qs_eng = {"tool": engine, "query_list": parsed_qs}
                    doc["_sub_queries"].append(parsed_qs_eng)
                    
                    # 加入待搜索队列（记录 batch 内索引、引擎和 query）
                    searches_to_run.append((j, engine, parsed_qs))
                else:
                    # 没有 Tool Call，也没有 Answer，可能是超长截断或意外结束
                    doc["_hop_count"] += 1
                    if finish_reason == "length" or doc["_hop_count"] >= args.max_hops:
                        doc["_status"] = "finished"
                        doc["_llm_answer"] = "FAIL_LENGTH" if finish_reason == "length" else "FAIL_MAX_HOPS"
                        doc[f"{args.rank_type}_score"] = -1.0
                    else:
                        # 强制给模型一个 rethink 提示（根据业务场景，也可以直接判定失败）
                        doc["_current_prompt"] += "\nWait, you didn't output an action. Please use <tool_call> or </answer>."
                        doc["_status"] = "ready_for_hop"
        
        # ====== 并发执行外部搜索 ======
        if searches_to_run:
            print(f"Executing {len(searches_to_run)} searches for this batch...")
            docs_by_state = execute_searches(searches_to_run, top_doc=args.num_docs_per_search, use_tqdm=True)
            
            for list_idx, doc_list in docs_by_state.items():
                target_doc = batch_docs[list_idx]
                if not doc_list: 
                    tool_response_str = "<tool_response>\nNo results found.\n</tool_response>\n\n<reasoning>\n"
                else:
                    target_doc["_golden_urls"].extend(doc_list)
                    results_str = join_docs_to_string(doc_list, doc_features=args.doc_features)[:2048]
                    tool_response_str = f"<tool_response>\n{results_str}\n</tool_response>\n\n<reasoning>\n"
                
                # 截断新增加的 tool_response，保证总长度不超限
                current_ids = tokenizer.encode(target_doc["_current_prompt"], add_special_tokens=False)
                tool_ids = tokenizer.encode(tool_response_str, add_special_tokens=False)
                
                max_total_len = args.max_length - args.max_response - 10
                available_space = max_total_len - len(current_ids)
                
                if len(tool_ids) > available_space:
                    closing_tag = "\n</tool_response>\n\n<reasoning>\n"
                    closing_ids = tokenizer.encode(closing_tag, add_special_tokens=False)
                    keep_len = available_space - len(closing_ids)
                    
                    if keep_len > 0:
                        truncated_tool_ids = tool_ids[:keep_len]
                        tool_response_str = tokenizer.decode(truncated_tool_ids) + closing_tag
                    else:
                        tool_response_str = f"<tool_response>\n[Truncated]\n</tool_response>\n\n<reasoning>\n"
                
                # IMPORTANT: append <reasoning> to prompt the model to continue its thinking process
                target_doc["_current_prompt"] += tool_response_str
                
                target_doc["_status"] = "ready_for_hop"
                target_doc["_hop_count"] += 1
                
                # 如果已经超限，直接标为结束
                if target_doc["_hop_count"] >= args.max_hops:
                    target_doc["_status"] = "finished"
                    target_doc["_llm_answer"] = "FAIL_MAX_HOPS"
                    target_doc[f"{args.rank_type}_score"] = -1.0

        # ====== 增量追加文件 ======
        with open(args.output_file, 'a', encoding='utf-8') as f:
            for doc in batch_docs:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')
        finished_count += sum(1 for d in batch_docs if d.get("_status") == "finished")

    print(f"\nRun complete! Output saved to {args.output_file}")
    print(f"Total Finished: {finished_count} / {len(dataset)}")
    if finished_count < len(dataset):
        print(f"Tip: Run the script again using -i {args.output_file} to continue the next hop for the remaining items.")

if __name__ == '__main__':
    main()