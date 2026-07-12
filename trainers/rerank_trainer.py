import json, re, sys, toml
from typing import List
import torch
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
import os
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import strftime, gmtime
try:
    from vllm import LLM, SamplingParams
    from trl import GRPOTrainer, GRPOConfig
    from trl.extras.profiling import profiling_context
    from trl.models import unwrap_model_for_generation
except ImportError:
    LLM, SamplingParams = None, None
    GRPOTrainer=ImportError
    GRPOConfig,profiling_context,unwrap_model_for_generation=None,None, None
import gc
import copy
from typing import List
from contextlib import nullcontext

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from utils.retrival import ddg_scraping, perplexity_scraping
from utils.llm_interface import ParallelLLMProcessor
from utils.search_tools import *
from utils.scoring import get_score_from_generation_output, get_score_from_vllm_output

SEARCH_ENGINES = {"ddg": ddg_scraping, "perplexity": perplexity_scraping}

# --- Helper for Search Execution ---
def execute_searches(searches_to_run, top_doc=5, use_tqdm=False):
    docs_by_state = {idx: [] for idx, _, _ in searches_to_run}
    search_tasks = []
    for state_idx, engine, qs in searches_to_run:
        if isinstance(engine, str):
            search_func = SEARCH_ENGINES.get(engine, perplexity_scraping)
        else:
            search_func = perplexity_scraping

        for query in qs:
            search_tasks.append({'state_idx': state_idx, 'func': search_func, 'query': query})
    if len(search_tasks)<1:
        print("*********************searches_to_run error**********************")
        print(searches_to_run)
        return {}
    
    with ThreadPoolExecutor(max_workers=len(search_tasks)) as executor:
        future_to_task = {executor.submit(task['func'], task['query'], top_doc): task for task in search_tasks}
        
        # Conditionally wrap in tqdm or iterate directly
        iterator = as_completed(future_to_task)
        if use_tqdm:
            iterator = tqdm(iterator, total=len(search_tasks), desc="Executing Searches", leave=False)
            
        for future in iterator:
            task = future_to_task[future]
            state_idx = task['state_idx']
            try:
                docs_by_state[state_idx].extend(future.result())
            except Exception as e:
                print(f"Search query {task['query']} failed for state {state_idx}: {e}")
    return docs_by_state

def extract_query(input_str):
    pattern = r"Query:\s*(.*?)(?=\n|$)"
    match = re.search(pattern, input_str)
    if match:
        return match.group(1).strip()
    return ""

# --- Inference Functions FIX ---
def batch_inference_fix(model, tokenizer, queries, templates=None, batch_size=4, num_doc=3, doc_features="url,title,passage", stop_hop=2, max_response=2048, is_print=False, is_think=False, mode="eval"):
    """
    Optimized batch inference with:
    1. No re-tokenization in loop (operates on Token IDs).
    2. Correct Padding Side handling (Left Padding for Causal LM).
    3. Robust Distributed Sync.
    4. Consistent Train-Mode Masking.
    """
    all_final_states = []
    
    # Pre-compute special token IDs
    yes_token_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_token_id = tokenizer.encode("no", add_special_tokens=False)[0]
    answer_tag_ids = tokenizer.encode("</answer>", add_special_tokens=False)
    tool_call_start_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    tool_call_end_ids = tokenizer.encode("</tool_call>", add_special_tokens=False)

    # Ensure pad_token_id is set
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        
    is_dist = dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

    # Process in batches
    pbar = tqdm(range(0, len(queries), batch_size), desc="Batch Inference (Fix)") if (is_print and rank == 0) else range(0, len(queries), batch_size)
    
    for i in pbar:
        batch_queries = queries[i:i+batch_size]
        
        # 1. Initialize State for this batch
        # We maintain lists of tokens instead of strings to avoid re-encoding drift
        active_states = []
        initial_prompts = []
        
        for idx, qd in enumerate(batch_queries):
            # query = qd[0]
            # docs_json = qd[1]
            # docs = join_docs_to_string(docs_json, doc_features, return_list=True)
            # result_str = "\n".join([f"[{i}] {url}" for i, url in enumerate(docs, start=1)]) + "\n"
            
            # original_idx = i + idx
            # sys_prompt = templates.get("prompt_system").format(cur_date=strftime("%Y-%m-%d", gmtime()))
            # usr_prompt = templates.get("prompt_user").format(query=query, docs=result_str)
            # msg = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
            query = extract_query(qd[1]["content"])
            msg = qd
            original_idx = i + idx


            prompt_str = tokenizer.apply_chat_template(msg, tools=SEARCH_TOOLS, add_generation_prompt=True, tokenize=False)
            if not is_think:
                prompt_str += "<think>\n\n</think>\n\n<reasoning>\n\n</reasoning>\n"
            else:
                prompt_str += "<think>\n\n</think>\n\n<reasoning>\n"
            initial_prompts.append(prompt_str)
            
            state = {
                'original_idx': original_idx,
                'query': query,
                'prompt': prompt_str, # Initialize prompt with initial text
                'token_ids': [], # Maintained list of all token IDs
                'train_mask': [], # 0 for prompt/tool, 1 for completion
                'completion_id': [], # For train mode return
                'tool_mask': [], # For train mode return
                'finished': False,
                'hop_count': 0,
                'answer': "",
                'golden_urls': [],
                'sub_queries': [],
                'pointwise_score': 0.0
            }
            active_states.append(state)
        # 2. Initial Tokenization (ONCE)
        # Use left padding for generation
        encodings = tokenizer(initial_prompts, return_tensors='pt', padding=True, padding_side='left')
        
        # Distribute initial tokens to states
        batch_input_ids = encodings['input_ids'].tolist() # Convert to list for easy manipulation
        
        for idx, state in enumerate(active_states):
            # Remove padding for storage in state
            raw_ids = batch_input_ids[idx]
            # Find first non-pad index
            try:
                first_valid = next(i for i, x in enumerate(raw_ids) if x != tokenizer.pad_token_id)
            except StopIteration:
                first_valid = 0
            
            valid_ids = raw_ids[first_valid:]
            state['token_ids'] = valid_ids
            
            # Initialize masks (Prompt is masked out = 0)
            if mode == "train":
                state['train_mask'] = [0] * len(valid_ids)
                state["prompt_id"] = valid_ids # Record initial prompt
                state["last_input_len"] = len(valid_ids)

        # 3. Generation Loop
        while True:
            # --- Distributed Synchronization ---
            # Check if everyone is finished
            local_finished = all(s['finished'] for s in active_states)
            if is_dist:
                flag_tensor = torch.tensor([1 if local_finished else 0], device=model.device)
                dist.all_reduce(flag_tensor, op=dist.ReduceOp.MIN)
                global_finished = (flag_tensor.item() == 1)
            else:
                global_finished = local_finished
                
            if global_finished:
                break
                
            current_batch_ids = []
            for state in active_states:
                current_batch_ids.append(torch.tensor(state['token_ids'], dtype=torch.long))
            
            # Pad sequences to form a batch (Left padding for generation)
            # pad_sequence pads to the right by default, so we flip -> pad -> flip
            reversed_ids = [t.flip(0) for t in current_batch_ids]
            padded_reversed = pad_sequence(reversed_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
            input_tensor = padded_reversed.flip(1).to(model.device)
            
            attention_mask = (input_tensor != tokenizer.pad_token_id).long().to(model.device)
            
            # --- Generate ---
            # We generate a chunk. If a stop sequence is hit, we handle it.
            with torch.no_grad():
                current_max_len = max([sum(1 for m in s['tool_mask'] if m == 1.0) for s in active_states if not s['finished']], default=0)
                remaining_tokens = max(1, max_response - current_max_len)
                # However, removing re-tokenization is already a big win.
                outputs = model.generate(
                    input_ids=input_tensor,
                    attention_mask=attention_mask,
                    max_new_tokens=remaining_tokens, # ONLY GENERATE WHAT IS LEFT!
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=True, # As per original
                    temperature=0.7,
                    # use_cache=False,
                    output_scores=True,
                    output_logits=True,
                    return_dict_in_generate=True,
                    stop_strings=["</answer>", "</tool_call>"], # Optional optimization
                    tokenizer=tokenizer,
                )
            
            # --- Process Outputs ---
            # Extract new tokens
            input_len = input_tensor.shape[1]
            generated_sequences = outputs.sequences[:, input_len:]
            
            searches_to_run = []
            
            for idx, state in enumerate(active_states):
                if state['finished']:
                    continue
                    
                # Get new tokens for this sample
                # Note: generated_sequences might contain padding if some samples finished early in the batch generation
                # But since do_sample=False and we assume greedy, it produces EOS.
                
                new_ids = generated_sequences[idx].tolist()
                
                # --- FIX: Precise Truncation to Prevent Mask/Padding Misalignment ---
                # Remove batch right-padding if this sequence finished early
                while new_ids and new_ids[-1] == tokenizer.pad_token_id and tokenizer.pad_token_id != tokenizer.eos_token_id:
                    new_ids.pop()

                # Iteratively decode to find precise stop boundary, avoiding trailing garbage tokens
                valid_len = len(new_ids)
                current_text = ""
                for i_tok, tid in enumerate(new_ids):
                    current_text += tokenizer.decode([tid], skip_special_tokens=True)
                    if "</answer>" in current_text or "</tool_call>" in current_text:
                        valid_len = i_tok + 1
                        break
                new_ids = new_ids[:valid_len]
                
                hit_eos = False
                if tokenizer.eos_token_id in new_ids:
                    hit_eos = True
                    new_ids = new_ids[:new_ids.index(tokenizer.eos_token_id)]
                
                # Enforce max_response limit
                if mode == "train":
                    current_len = len(state['completion_id'])
                    if current_len + len(new_ids) > max_response:
                        allowed_len = max(0, max_response - current_len)
                        new_ids = new_ids[:allowed_len]
                        hit_eos = True # Force termination
                
                text_chunk = tokenizer.decode(new_ids, skip_special_tokens=True)
                
                # Append strictly valid, aligned tokens to state
                state['token_ids'].extend(new_ids)
                state['prompt'] += text_chunk
                
                if mode == "train":
                    state['train_mask'].extend([1] * len(new_ids)) # Mark as completion
                    state['completion_id'].extend(new_ids)
                    state['tool_mask'].extend([1.0] * len(new_ids)) # 1.0 for generation
                    # SAFEGUARD: Ensure mask sizes perfectly match token_ids size.
                    assert len(state['train_mask']) == len(state['token_ids']), "train_mask len mismatch"
                    assert len(state['tool_mask']) == len(state['completion_id']), "tool_mask len mismatch"
                
                # --- Logic Check ---
                # Check 1: Answer
                if "</answer>" in text_chunk:
                    state['finished'] = True
                    state['answer'] = extract_answer(state['prompt'])
                    
                    # Scoring
                    try:
                        score = get_score_from_generation_output(
                            generated_sequences[idx], 
                            outputs.logits, 
                            idx, 
                            answer_tag_ids, 
                            yes_token_id, 
                            no_token_id, 
                            tokenizer
                        )
                        state['pointwise_score'] = score
                    except Exception as e:
                        print(f"Error calculating score for idx {state['original_idx']}: {e}")
                        state['pointwise_score'] = -1.0
                    
                    continue
                
                # Check 2: Tool Call
                m = pat.search(text_chunk)
                if m:
                    engine, parsed_qs = parse_queries(m.group(1))
                    if isinstance(parsed_qs, list) and len(parsed_qs) == 0:
                        parsed_qs.append(state["query"])
                    
                    parsed_qs_eng = {"tool": engine, "query_list": parsed_qs}
                    state['sub_queries'].append(parsed_qs_eng)
                    searches_to_run.append((idx, engine, parsed_qs))
                    continue # Valid action found, skip EOS check
                
                # Check 3: EOS safety check (No valid action, but generation stopped)
                if hit_eos:
                    state['finished'] = True
                    state['answer'] = "FAIL_EOS"
                    continue
                
                # Check 4: Hop limit
                if state['hop_count'] >= stop_hop:
                    state['finished'] = True
                    state['answer'] = "FAIL_REASON_1"
            
            # --- Execute Searches (Blocking but optimized) ---
            if searches_to_run:
                # docs_by_state: {idx: [doc1, doc2...]}
                docs_by_state = execute_searches(searches_to_run, num_doc)
                
                for idx, doc_list in docs_by_state.items():
                    if not doc_list: continue
                    state = active_states[idx]
                    
                    state['golden_urls'].extend(doc_list)
                    results_str = join_docs_to_string(doc_list, doc_features=doc_features)
                    tool_response_text = f"<tool_response>\n{results_str}\n</tool_response>\n\n<reasoning>\n"
                    
                    # Encode Tool Response FIRST
                    tool_ids = tokenizer.encode(tool_response_text, add_special_tokens=False)

                    MAX_TOOL_TOKENS = 600
                    if len(tool_ids) > MAX_TOOL_TOKENS:
                        tool_ids = tool_ids[:MAX_TOOL_TOKENS]
                        closing_tag_ids = tokenizer.encode("\n</tool_response>\n\n<reasoning>\n", add_special_tokens=False)
                        tool_ids.extend(closing_tag_ids)
                        tool_response_text = tokenizer.decode(tool_ids, skip_special_tokens=False)

                    # Update Prompt String
                    state['prompt'] += tool_response_text
                    
                    # Append to state
                    state['token_ids'].extend(tool_ids)
                    
                    if mode == "train":
                        state['train_mask'].extend([0] * len(tool_ids)) # Mask out tool output
                        state['completion_id'].extend(tool_ids)
                        state['tool_mask'].extend([0.0] * len(tool_ids)) # 0.0 for tool
                        
                    state['hop_count'] += 1
            
            # If no searches and no one finished, we might be in an infinite loop if model keeps generating.
            if 'outputs' in locals(): 
                # Specifically clear logits tuple to free GPU memory
                if hasattr(outputs, 'logits'):
                    del outputs.logits
                del outputs
            if 'outputs' in locals(): del outputs
            if 'generated_sequences' in locals(): del generated_sequences
            if 'input_tensor' in locals(): del input_tensor
            if 'attention_mask' in locals(): del attention_mask
            if 'padded_reversed' in locals(): del padded_reversed
            gc.collect()
            torch.cuda.empty_cache()
        
        # Cleanup before returning
        for s in active_states:
            if 'token_ids' in s: del s['token_ids']
            if 'train_mask' in s and mode != "train": del s['train_mask']

        all_final_states.extend(active_states)

    all_final_states.sort(key=lambda s: s['original_idx'])
    return all_final_states

def vllm_batch_inference(model, tokenizer, queries, templates=None, batch_size=None, num_doc=3, doc_features="url,title,passage", stop_hop=3, max_response=1024, is_print=False, is_think=False, mode="eval"):
    """
    Batch inference using vLLM backend.
    Note: 'batch_size' is largely handled by vLLM's internal scheduler, but we can process in chunks if queries list is huge.
    """
    if LLM is None or not isinstance(model, LLM):
        raise ImportError("vLLM is not installed or model is not a vLLM engine instance.")

    all_final_states = []
    
    # Pre-compute special token IDs (for scoring/masking if needed)
    yes_token_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_token_id = tokenizer.encode("no", add_special_tokens=False)[0]
    answer_tag_ids = tokenizer.encode("</answer>", add_special_tokens=False)
    
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    
    # Use vLLM's SamplingParams
    # We stop at tool call or answer end
    stop_strings = ["</answer>", "</tool_call>"]
    sampling_params = SamplingParams(
        temperature=0.0, # Greedy decoding
        max_tokens=max_response,
        stop=stop_strings,
        skip_special_tokens=False, # We need to see special tokens if they are part of structure
        logprobs=5 # Enable logprobs for scoring
    )

    # If batch_size is not provided, process all at once (vLLM handles batching)
    # But for safety and memory, we default to a reasonable chunk size if user doesn't specify
    if batch_size is None:
        batch_size = len(queries)
        
    pbar = tqdm(range(0, len(queries), batch_size), desc="vLLM Inference") if is_print else range(0, len(queries), batch_size)

    for i in pbar:
        batch_queries = queries[i:i+batch_size]
        
        # Initialize States
        active_states = []
        for idx, qd in enumerate(batch_queries):
            if isinstance(qd, tuple) or (isinstance(qd, list) and not isinstance(qd[0], dict)):
                query = qd[0]
                docs_json = qd[1]
                docs = join_docs_to_string(docs_json, doc_features, return_list=True)
                result_str = "\n".join([f"[{i}] {url}" for i, url in enumerate(docs, start=1)]) + "\n"
                
                original_idx = i + idx
                sys_prompt = templates.get("prompt_system").format(cur_date=strftime("%Y-%m-%d", gmtime()))
                usr_prompt = templates.get("prompt_user").format(query=query, webpages=result_str)
                msg = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
            else:
                query = extract_query(qd[1]["content"])
                msg = qd
                original_idx = i + idx
            
            if tokenizer.chat_template:
                prompt_str = tokenizer.apply_chat_template(msg, tools=SEARCH_TOOLS, add_generation_prompt=True, tokenize=False)
                if not is_think:
                    prompt_str += "<think>\n\n</think>\n\n<reasoning>\n\n</reasoning>\n"
                else:
                    prompt_str += "<think>\n\n</think>\n\n<reasoning>\n"
            else:
                prompt_str = f"{sys_prompt}\n{usr_prompt}"

            # Initial encode to get prompt IDs and masks

            state = {
                'original_idx': original_idx,
                'query': query,
                'prompt': prompt_str, # vLLM takes text (or tokens)
                'token_ids': [], # Maintain for consistency
                'prompt_id': [], # Save initial prompt
                'train_mask': [],
                'completion_id': [],
                'tool_mask': [],
                'finished': False,
                'hop_count': 0,
                'answer': "",
                'golden_urls': [],
                'sub_queries': []
            }
            
            if mode == "train":
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                state['token_ids'] = prompt_ids
                state['prompt_id'] = prompt_ids
                state['train_mask'] = [0] * len(prompt_ids)
                
            active_states.append(state)

        # Loop for multi-hop
        while True:
            # Filter unfinished
            unfinished_states = [s for s in active_states if not s['finished']]
            if not unfinished_states:
                break
                
            # Prepare inputs for vLLM
            # We use 'prompt' which accumulates history
            prompts = [s['prompt'] for s in unfinished_states]
            
            # Generate
            # use_tqdm=False to avoid noise in loop
            outputs = model.generate(prompts, sampling_params, use_tqdm=False)
            
            searches_to_run = []
            
            # Process outputs
            for s_idx, output in enumerate(outputs):
                state = unfinished_states[s_idx]
                
                # Get generated text
                # vLLM returns RequestOutput objects
                # outputs[i].outputs[0].text is the generated text
                generated_text = output.outputs[0].text
                
                # We need to handle the case where vLLM stripped the stop string if include_stop_str_in_output is False (default)
                # But we might need to append it back to maintain prompt integrity for next turn
                finish_reason = output.outputs[0].finish_reason
                stop_reason = output.outputs[0].stop_reason
                
                # Heuristic: if we stopped due to stop string, append it back
                if stop_reason == "</answer>":
                    generated_text += "</answer>"
                elif stop_reason == "</tool_call>":
                    generated_text += "</tool_call>"
                # If finish_reason is length, we might have partial output
                
                # Update State Text
                state['prompt'] += generated_text
                
                # Update Token IDs / Masks (Requires encoding the new chunk)
                # This is the overhead of vLLM loop if we need exact token tracking for training
                # But typically vLLM is for inference only. We do it for consistency.
                if mode == "train":
                    new_ids = tokenizer.encode(generated_text, add_special_tokens=False)
                    state['token_ids'].extend(new_ids)
                    state['train_mask'].extend([1] * len(new_ids))
                    state['completion_id'].extend(new_ids)
                    state['tool_mask'].extend([1.0] * len(new_ids))

                # Logic Check
                if "</answer>" in generated_text:
                    state['finished'] = True
                    state['answer'] = extract_answer(state['prompt'])
                    
                    # Scoring
                    state['pointwise_score'] = get_score_from_vllm_output(output, answer_tag_ids, yes_token_id, no_token_id)
                    
                    continue
                
                m = pat.search(generated_text)
                if m:
                    engine, parsed_qs = parse_queries(m.group(1))
                    if isinstance(parsed_qs, list) and len(parsed_qs) == 0:
                        parsed_qs.append(state["query"])
                    
                    # Store search task
                    # Map back to original index in active_states
                    # unfinished_states is a subset, but object reference 'state' is same
                    # We need the index in active_states to group searches efficiently? 
                    # Actually execute_searches takes an ID. We can use original_idx or just index in active_states list.
                    # Let's use index in active_states list.
                    active_idx = active_states.index(state)
                    
                    parsed_qs_eng = {"tool": engine, "query_list": parsed_qs}
                    state['sub_queries'].append(parsed_qs_eng)
                    searches_to_run.append((active_idx, engine, parsed_qs))
                else:
                    # If stopped but not for tool/answer (e.g. max tokens), mark finished or fail
                    if state['hop_count'] >= stop_hop:
                        state['finished'] = True
                        state['answer'] = "FAIL_REASON_1"
                    # Else, it might be just a partial generation that stopped?
                    # With stop_strings, it should be one of them. 
                    # If it hit max_tokens, we probably should stop.
                    if finish_reason == "length":
                        state['finished'] = True
                        state['answer'] = "FAIL_LENGTH"

            # Execute Searches
            if searches_to_run:
                docs_by_state = execute_searches(searches_to_run, num_doc)
                
                for active_idx, doc_list in docs_by_state.items():
                    if not doc_list: continue
                    state = active_states[active_idx]
                    
                    state['golden_urls'].extend(doc_list)
                    results_str = join_docs_to_string(doc_list, doc_features=doc_features)
                    tool_response_text = f"<tool_response>\n{results_str}\n</tool_response>"
                    
                    # Update Prompt
                    state['prompt'] += tool_response_text
                    
                    # Update IDs
                    if mode == "train":
                        tool_ids = tokenizer.encode(tool_response_text, add_special_tokens=False)
                        state['token_ids'].extend(tool_ids)
                        state['train_mask'].extend([0] * len(tool_ids))
                        state['completion_id'].extend(tool_ids)
                        state['tool_mask'].extend([0.0] * len(tool_ids))
                        
                    state['hop_count'] += 1
            
            # Check hop count for those who didn't search but are still running (shouldn't happen with greedy logic above)
            for s in unfinished_states:
                if not s['finished'] and s['hop_count'] >= stop_hop:
                        s['finished'] = True
                        s['answer'] = "FAIL_REASON_1"

        # Cleanup
        for s in active_states:
            if 'token_ids' in s: del s['token_ids']
            if 'train_mask' in s and mode != "train": del s['train_mask']

        all_final_states.extend(active_states)
    all_final_states.sort(key=lambda s: s['original_idx'])
    return all_final_states

def oai_batch_inference(model_name, tokenizer, queries, templates=None, batch_size=4, num_doc=3, doc_features="url,title,passage", stop_hop=3,is_print=False):
    all_final_states = []
    pat = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
    
    pbar = tqdm(range(0, len(queries), batch_size), desc="Batch Inference") if is_print else range(0, len(queries), batch_size)
    for i in pbar:
        model = ParallelLLMProcessor(
            model_name=model_name, stop=["</tool_call>", "</answer>"]
        )
    
        batch_queries = queries[i:i+batch_size]
        active_states = []
        for idx, qd in enumerate(batch_queries):
            query=qd[0]
            docs_json=qd[1]
            docs=join_docs_to_string(docs_json,doc_features,return_list=True)

            result_str = "\n".join([f"[{i}] {url}" for i, url in enumerate(docs, start=1)]) + "\n"

            original_idx = i + idx
            sys_prompt = templates.get("prompt_system").format(cur_date=strftime("%Y-%m-%d", gmtime()))
            usr_prompt = templates.get("prompt_user").format(query=query, webpages=result_str)

            prompt = ""
            if tokenizer and hasattr(tokenizer, 'chat_template') and tokenizer.chat_template:
                msg=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]
                prompt = tokenizer.apply_chat_template(msg, tools=SEARCH_TOOLS, add_generation_prompt=True, tokenize=False)
            else:
                prompt = f"You are a smart agent, and we have tools' schema:{json.dumps(SEARCH_TOOLS, indent=2)}\n{sys_prompt}\n\n{usr_prompt}"

            active_states.append({
                'original_idx': original_idx, 'query': query, 'prompt': prompt, 'answer': "", 'sub_queries': [], 
                'finished': False, 'hop_count': 0, 'golden_urls': []
            })

        while any(not s["finished"] for s in active_states):
            prompts_to_process = []
            indices_to_process = []
            
            for state_idx, state in enumerate(active_states):
                if not state["finished"]:
                    if state['hop_count'] >= stop_hop:
                        state['finished'] = True
                        state['answer'] = "FAIL_REASON_1"
                        continue

                    prompts_to_process.append(state["prompt"])
                    indices_to_process.append(state_idx)

            if not prompts_to_process:
                break
            new_texts = model.generate(prompts_to_process)
            searches_to_run = []
            for text_idx, new_text in enumerate(new_texts):
                state_idx = indices_to_process[text_idx]
                state = active_states[state_idx]

                if not new_text:
                    new_text=""

                # Handle potential missing stop tokens if the model stops right at them
                if "<tool_call>" in new_text and "</tool_call>" not in new_text:
                    new_text += "</tool_call>"
                elif "<answer>" in new_text and "</answer>" not in new_text:
                    new_text += "</answer>"

                state['prompt'] += new_text

                if "</answer>" in new_text:
                    state['answer'] = extract_answer(state['prompt'])
                    state['finished'] = True
                    continue
                
                m = pat.search(new_text)
                if m:
                    engine, parsed_qs = parse_queries(m.group(1))
                    # print(parsed_qs)
                    if isinstance(parsed_qs, list) and len(parsed_qs) == 0:
                        parsed_qs.append(state["query"])
                    parsed_qs_eng = {"tool": engine, "query_list": parsed_qs}
                    state['sub_queries'].append(parsed_qs_eng)
                    searches_to_run.append((state_idx, engine, parsed_qs))
                else:
                    if rethink_prompt in state['prompt']:
                        state['finished'] = True
                        state['answer'] = "FAIL_REASON_2"
                        continue
                    state['prompt'] += rethink_prompt

            if searches_to_run and len(searches_to_run)>0:
                # Execute searches
                docs_by_state = execute_searches(searches_to_run, num_doc)
                
                for state_idx, doc_list in docs_by_state.items():
                    if not doc_list: continue
                    state = active_states[state_idx]

                    state['golden_urls'].extend(doc_list)
                    results_str = join_docs_to_string(doc_list, doc_features=doc_features)
                    
                    state['prompt'] += f"<tool_response>\n{results_str}\n</tool_response>"
                    state['hop_count'] += 1

        all_final_states.extend(active_states)

    all_final_states.sort(key=lambda s: s['original_idx'])
    return all_final_states

class SearchTrainer(GRPOTrainer):
    def __init__(self, model, tokenizer, reward_funcs, args: GRPOConfig, train_dataset,
                    eval_dataset=None,
                    eval_collator=None, templates=None,hop_penalty=0.02,
                    generation_backend="hf",
                    **kwargs
    ):
        # Store templates for online generation
        if templates==None:
            templates = toml.load(f'./prompts/prompt_searchwise_v2.toml')
        self.templates = templates

        # Manually set up reward functions
        if not hasattr(self, 'reward_funcs') or self.reward_funcs is None:
            self.reward_funcs = []
        if reward_funcs is not None:
            if not isinstance(reward_funcs, list):
                reward_funcs = [reward_funcs]
            self.reward_funcs.extend(reward_funcs)

        format_reward_func = self._make_format_reward_func()
        self.reward_funcs.append(format_reward_func)
        
        accuracy_reward_func = self._make_accuracy_reward_func()
        self.reward_funcs.append(accuracy_reward_func)
        self.hop_penalty=hop_penalty
        self.threshold=0.2

        hop_penalty_reward_func = self._make_hop_penalty_reward_func(hop_penalty=self.hop_penalty)
        self.reward_funcs.append(hop_penalty_reward_func)

        self.generation_backend = generation_backend

        super().__init__(
            model=model,
            args=args,
            reward_funcs=self.reward_funcs,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            **kwargs,
        )
        self.tools=True
        print(f"--- SearchTrainer Initialized for Online Training ---")
    def _make_format_reward_func(self):
        """
        Academic Standard Format Reward: Strict Binary Reward (0.0 or 1.0)
        Enforces EXACT matches for the two allowed trajectories:
        1. 0-hop: <answer>yes|no</answer>
        2. Multi-hop: <tool_call>...</tool_call> ... <reasoning>...</reasoning> <answer>yes|no</answer>
        """
        def format_reward_func(completions, **kwargs):
            rewards = []
            # 匹配直接回答 (0-hop)，允许 yes/no 附近有空白符或换行
            pattern_direct = re.compile(r'^\s*<answer>\s*(yes|no)\s*</answer>\s*$', re.IGNORECASE)
            # 必须有 tool_call，最后必须经过 reasoning 思考，并以 answer 结尾
            pattern_tool = re.compile(r'^\s*<tool_call>.*?</tool_call>.*?<reasoning>.*?</reasoning>.*?<answer>\s*(yes|no)\s*</answer>\s*$', re.IGNORECASE | re.DOTALL)

            for text in completions:
                text = text.strip()
                if pattern_direct.fullmatch(text):
                    rewards.append(1.0)
                elif pattern_tool.fullmatch(text):
                    rewards.append(1.0)
                elif "<tool_call>" in text and "</tool_call>" in text:
                    rewards.append(0.5)
                else:
                    print('----------------------')
                    print(repr(text))
                    print('----------------------')
                    rewards.append(0.0)
            return rewards
        return format_reward_func
    def _make_accuracy_reward_func(self):
        """
        Academic Standard Accuracy Reward: Pure distance-based outcome.
        R = 1.0 - |pred - gt|
        """
        def accuracy_reward_func(completions: List[str], **kwargs) -> List[float]:
            ground_truths_list = kwargs.get("ground_truth") 
            if ground_truths_list is None:
                raise ValueError("Reward function expected 'ground_truth' in batch kwargs, but it was not found.")

            rewards = []
            pointwise_scores = getattr(self, "_current_pointwise_scores", [0.0] * len(completions))
            
            for i, completion in enumerate(completions):
                gt = ground_truths_list[i]
                if isinstance(gt, list): gt = gt[0]
                try: gt = float(gt)
                except ValueError: gt = 0.0
                
                pred = float(pointwise_scores[i])
                hops = int(getattr(self, "_current_hop_counts", [0] * len(completions))[i])
                
                # Check for structural failure. If no valid answer, accuracy reward is forfeited (0.0).
                if "</answer>" not in completion:
                    rewards.append(0.0)
                else:
                    error = abs(pred - gt)
                    
                    if hops == 0:
                        if error <= self.threshold:
                            reward = 1.0 - error
                        else:
                            reward = -1.0
                    else:
                        if error <= self.threshold:
                            reward = 1.0 - error
                        else:
                            reward = self.hop_penalty
                    
                    rewards.append(reward)

            if os.environ.get("LOCAL_RANK", "0") == "0" and len(completions) > 0:
                gt_0 = ground_truths_list[0]
                if isinstance(gt_0, list): gt_0 = gt_0[0]
                try: gt_0 = float(gt_0)
                except ValueError: gt_0 = 0.0
                print(f">>> [DEBUG REWARD] GT: {gt_0} | Pred: {pointwise_scores[0]} | Tool Calls: {getattr(self, '_current_hop_counts', [0])[0]} | Acc Reward: {rewards[0]}")

            return rewards
        return accuracy_reward_func

    def _make_hop_penalty_reward_func(self, hop_penalty=0.15):
        """
        This reward function penalizes the model for taking more reasoning hops (tool calls) to encourage efficiency.
        """
        def hop_penalty_reward_func(completions: List[str], **kwargs) -> List[float]:
            hop_counts = getattr(self, "_current_hop_counts", [0] * len(completions))
            rewards = []
            for i in range(len(completions)):
                actual_tool_calls = int(hop_counts[i])
                # Deduct hop_penalty for each tool call to penalize excessive searching
                rewards.append(-abs(hop_penalty) * actual_tool_calls)
            return rewards
        return hop_penalty_reward_func

    def _generate_single_turn(self, prompts: list):
        mode = "train" if self.model.training else "eval"
        backend = self.generation_backend
        # During training, the model must generate the <think> tag itself.
        # Setting is_think=True prevents the inference functions from adding it to the prompt.
        is_think_for_training = False
        if backend == 'vllm':
            llm_engine = getattr(self, "llm", None)
            if llm_engine is None:
                llm_engine = getattr(self, "vllm_engine", None)
            
            if llm_engine is None:
                raise ValueError("generation_backend='vllm' but no vLLM engine found. Ensure use_vllm=True in GRPOConfig or self.vllm_engine is set.")
            
            # vLLM Inference
            final_states = vllm_batch_inference(
                model=llm_engine,
                tokenizer=self.processing_class,
                queries=prompts,
                templates=self.templates,
                batch_size=len(prompts),
                max_response=self.args.max_completion_length,
                is_think=is_think_for_training,
                is_print=False,
                mode=mode
            )
        else:
            with (
                profiling_context(self, "transformers.generate"),
                unwrap_model_for_generation(
                    self.model_wrapped,
                    self.accelerator,
                    gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                    generation_kwargs=self.generation_kwargs,  # Override model.generation_config with generation_kwargs to fix transformers#42762
                ) as unwrapped_model,
                torch.no_grad(),
                nullcontext(),
                # FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                final_states = batch_inference_fix(
                    model=unwrapped_model,
                    tokenizer=self.processing_class,
                    templates=self.templates,
                    queries=prompts,
                    batch_size=4,
                    max_response=self.args.max_completion_length,
                    is_think=is_think_for_training,
                    is_print=False,
                    mode=mode
                )
        # prompt_ids = [state["prompt_id"] for state in final_states]
        prompt_ids = [state["prompt_id"] for state in final_states]
        completion_ids = [state["completion_id"] for state in final_states]
        tool_masks = [state["tool_mask"] for state in final_states]

        # Save pointwise scores and hop counts to self so the reward function can access them
        self._current_pointwise_scores = [state.get("pointwise_score", 0.0) for state in final_states]
        self._current_hop_counts = [state.get("hop_count", 0) for state in final_states]
        max_response = self.args.max_completion_length
        for i in range(len(completion_ids)):
            if len(completion_ids[i]) > max_response:
                completion_ids[i] = completion_ids[i][:max_response]
                tool_masks[i] = tool_masks[i][:max_response]

        if os.environ.get("LOCAL_RANK", "0") == "0":
            start=0
            list1=completion_ids[start]
            list2=tool_masks[start]
            print("======",len(list1), len(list2))
            filtered_with_index = [a for idx, (a, b) in enumerate(zip(list1, list2)) if (b == 1 or b == 0)]
            decoded_text = self.processing_class.decode(
                filtered_with_index,
                skip_special_tokens=True
            )
            pred = self._current_pointwise_scores[start]
            hops = self._current_hop_counts[start]
            print(f"\n>>> [DEBUG GENERATE] Hop Count (Tool Calls): {hops} | Pred Score: {pred}")
            print(f">>> [DEBUG GENERATE] completion_text:\n{decoded_text}\n")

        logprobs = None  # not used in this case
        extra_fields = {
            "pointwise_score": self._current_pointwise_scores,
            "hop_count": self._current_hop_counts
        }  # Include scores and hops if needed downstream

        return prompt_ids, completion_ids, tool_masks, logprobs, extra_fields
        
    def _generate(self, prompts: list):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # Copy the prompts to avoid modifying the original list
        prompts = copy.deepcopy(prompts)

        prompt_ids, completion_ids, tool_mask, logprobs, extra_fields = self._generate_single_turn(prompts)

        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

        # Get completion length per sequence, used for logging
        prompt_lengths = torch.tensor([len(ids) for ids in prompt_ids], device=device)
        if tool_mask is not None:  # count only non-tool tokens (tool_mask=1)
            completion_lengths = torch.tensor([sum(mask) for mask in tool_mask], device=device)
        else:
            completion_lengths = torch.tensor([len(ids) for ids in completion_ids], device=device)
        agg_prompt_lengths = self.accelerator.gather(prompt_lengths)
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        total_prompt_tokens = agg_prompt_lengths.sum()
        total_completion_tokens = agg_completion_lengths.sum()  # = num_items_in_batch, required for the DAPO loss

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += (total_prompt_tokens + total_completion_tokens).item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # Identify sequences that terminated with EOS and log their lengths
        eos_and_pad = [self.eos_token_id, self.pad_token_id]
        is_truncated = torch.tensor([(len(ids) > 0 and ids[-1] not in eos_and_pad) for ids in completion_ids], device=device)
        agg_is_truncated = self.accelerator.gather(is_truncated)
        self._metrics[mode]["completions/clipped_ratio"].append(agg_is_truncated.float().mean().item())
        term_completion_lengths = agg_completion_lengths[~agg_is_truncated]
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        gc.collect()
        torch.cuda.empty_cache()
        tool_images = []
        images = None
        prompt_ids = [torch.tensor(ids, dtype=torch.long, device=device) for ids in prompt_ids]
        completion_ids = [torch.tensor(ids, dtype=torch.long, device=device) for ids in completion_ids]
        if tool_mask is not None:
            tool_mask = [torch.tensor(mask, dtype=torch.bool, device=device) for mask in tool_mask]

        return (
            prompt_ids,
            completion_ids,
            tool_mask,
            completions,
            total_completion_tokens,
            logprobs,
            extra_fields,
            images,
            tool_images
        )

if __name__ == "__main__":
    # This main block is for demonstration and testing.
    try:
        templates = toml.load('../prompts/prompt_searchwise_v2.toml')
    except Exception as e:
        print(f"Warning: Could not load prompts from '../prompts/prompt_searchwise_v2.toml'. Using defaults. Error: {e}")
        templates = None

    qd = [("What is the name of the famous bridge in the birthplace of Gloria in D Major's composer?",[{"url":"https://www.uhaul.com/Tips/Towing/Trailer-User-Instructions-122/"}]),
        ("LANDR distribution vs distrokid",[{"url":"https://www.distrokid.com/Tips/Towing/Trailer-User-distrokid-122/"}])]

    MODEL_NAME = "Qwen/Qwen3-8B"
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")

    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")
    print("Model loaded successfully.")
    final_states = batch_inference_fix(
        model, 
        tokenizer, 
        queries=qd, 
        batch_size=2,
        is_print=True,
        templates=templates
    )

    # llm_engine = LLM(model=MODEL_NAME, tensor_parallel_size=8, logprobs_mode="processed_logits")
    # final_states = vllm_batch_inference(
    #     model=llm_engine, 
    #     tokenizer=tokenizer, 
    #     queries=qd, 
    #     templates=templates, 
    #     batch_size=len(qd),
    #     is_print=True,
    #     stop_hop=3,
    #     max_response=1024
    # )

    # final_states = oai_batch_inference('gpt-5.1', #gemini-2.5-flash
    #     None, 
    #     queries=qd, 
    #     templates=templates,
    #     batch_size=2,
    # )

    print("\n--- Inference Results ---")
    for result in final_states:
        print(json.dumps(result, indent=2, ensure_ascii=False))
