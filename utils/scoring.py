import torch
import torch.nn.functional as F
import math
import os
import re
import sys
import toml
from vllm.inputs.data import TokensPrompt
from vllm import LLM, SamplingParams
import numpy as np
from typing import Tuple

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from utils.tools import deal_example

IS_SOFTMAX=False

def get_gt(j):
    if j<0.4:
        return 0.
    elif j<0.5:
        return 0.33333333
    elif j<0.9:
        return 0.66666667
    else:
        return 1.

def sigmoid(x, k=0.5):
  if not isinstance(x, torch.Tensor):
    return 1 / (1 + math.exp(-k * x))
  return 1 / (1 + torch.exp(-k * x))

def get_score_from_yes_no_logprob(yes_logprob, no_logprob, is_softmax=IS_SOFTMAX):
    if not is_softmax:
        score = yes_logprob-no_logprob
        score = sigmoid(score)
    else:
        true_score = math.exp(yes_logprob)
        false_score = math.exp(no_logprob)
        total_prob = true_score + false_score
        if total_prob == 0:
            return 0.5 # Avoid division by zero; implies equal probability
        score = true_score / (true_score + false_score)
    return score

def get_score_from_yes_no(yes_logits, no_logits, is_softmax=IS_SOFTMAX):
    if not is_softmax:
        scores =  yes_logits - no_logits
        scores = sigmoid(scores)
    else:
        logits_pair = torch.stack([no_logits, yes_logits], dim=1)
        probabilities = F.softmax(logits_pair, dim=-1)
        scores = probabilities[:, 1]
    return scores

def get_score(logits, yes_token_id, no_token_id):

    last_token_logits = logits[:, -1, :]
    yes_logits = last_token_logits[:, yes_token_id]
    no_logits = last_token_logits[:, no_token_id]
    
    return get_score_from_yes_no(yes_logits, no_logits)


def get_score_from_generation_output(
    generated_sequence: torch.Tensor,
    all_step_scores: Tuple[torch.Tensor],  # 修正 tuple 类型写法（Python 3.9+ 兼容）
    batch_idx: int,
    end_token_id,
    yes_token_id,
    no_token_id,
    tokenizer=None
) -> float:
    """
    从Huggingface generate()的输出中，提取指定结束符前一个token的yes/no分数。

    :param generated_sequence: 模型生成的单个token ID序列 (1D Tensor)。
    :param all_step_scores: `generate()` 输出的scores元组，记录了每一步的logits。
                            每个元素形状: (batch_size, vocab_size)
    :param batch_idx: 当前序列在batch中的索引。
    :param end_token_id: 结束标记的token ID (例如 '</answer>' 的ID)。
    :param yes_token_id: 'yes' 的token ID。
    :param no_token_id: 'no' 的token ID。
    :return: 0-1之间的pointwise分数，如果失败则为-1.0。
    """
    try:
        # 校验输入张量维度（增加容错）
        if generated_sequence.dim() != 1:
            raise ValueError(f"generated_sequence 必须是1D张量，当前维度: {generated_sequence.dim()}")
        
        # 将Tensor转为list以便查找结束符位置
        gen_list = generated_sequence.tolist()
        def find_subsequence(full_list, sub_list):
            n = len(sub_list)
            for i in range(len(full_list) - n + 1):
                if full_list[i : i + n] == sub_list:
                    return i
            return -1
        try:
            end_token_pos = find_subsequence(gen_list, end_token_id)
        except ValueError:
            return -1.0

        try:
            end_token_pos = find_subsequence(gen_list, end_token_id)
        except ValueError:
            return -1.0

        # Try to find yes/no token at -1 or -2 positions relative to end_token
        target_indices = [end_token_pos - 1, end_token_pos - 2]
        
        for target_token_pos in target_indices:
            if target_token_pos < 0:
                continue
                
            # Check if we have logits for this position
            if target_token_pos >= len(all_step_scores):
                continue
                
            # Check if the generated token at this position is yes or no
            # generated_sequence contains the full sequence including prompt? 
            # Note: get_score_from_generation_output docstring says "generated_sequence: 模型生成的单个token ID序列".
            # Usually from model.generate output, it might include prompt if not sliced.
            # But the caller in rerank_trainer passes `generated_sequences[idx]` which is `outputs.sequences[:, input_len:]`.
            # So it is ONLY the generated part.
            # all_step_scores corresponds to generated steps.
            # So indexing matches.
            
            token_id = gen_list[target_token_pos]
            
            if token_id == yes_token_id or token_id == no_token_id:
                # Found the token, calculate score
                target_step_logits_tensor = all_step_scores[target_token_pos]

                if batch_idx < 0 or batch_idx >= target_step_logits_tensor.shape[0]:
                     continue # Should not happen
                     
                item_logits = target_step_logits_tensor[batch_idx]

                # ## --- Debug: View the top tokens in item_logits ---
                # if tokenizer is not None:
                #     if os.environ.get("LOCAL_RANK", "0") == "0":
                #         try:
                #             top_k = 10
                #             top_values, top_indices = torch.topk(item_logits, top_k)
                #             print(f"\n[Debug] BatchIdx: {batch_idx}, Pos: {target_token_pos}")
                #             print(f"[Debug] Top-{top_k} tokens in item_logits:")
                #             for val, idx in zip(top_values, top_indices):
                #                 token_str = tokenizer.decode([idx.item()])
                #                 print(f"  - '{token_str}' (id: {idx.item()}): {val.item():.4f}")
                            
                #             yes_str = tokenizer.decode([yes_token_id])
                #             no_str = tokenizer.decode([no_token_id])
                #             print(f"[Debug] Target tokens: '{yes_str}'({yes_token_id}): {item_logits[yes_token_id].item():.4f}, "
                #                 f"'{no_str}'({no_token_id}): {item_logits[no_token_id].item():.4f}")
                #         except Exception as e:
                #             print(f"[Debug] Failed to decode tokens: {e}")
                # # # -------------------------------------------------

                yes_logit = item_logits[yes_token_id]
                no_logit = item_logits[no_token_id]
                score = get_score_from_yes_no(torch.tensor([yes_logit]), torch.tensor([no_logit]))
                return float(score.item())

        # If no yes/no token found in expected positions
        return -1.0
    
    except Exception as e:
        # 捕获所有异常，打印错误信息并返回-1.0
        print(f"[Scoring Error] Failed to get score: {str(e)}")
        return -1.0


def get_score_from_vllm_output(output, answer_tag_ids, yes_token_id, no_token_id):
    """
    Extracts pointwise score from vLLM RequestOutput.
    Locates the position of </answer> and checks tokens before it.
    """
    try:
        gen_token_ids = list(output.outputs[0].token_ids)
        gen_logprobs = output.outputs[0].logprobs
        
        # Helper to find subsequence
        def find_subsequence(full_list, sub_list):
            n = len(sub_list)
            for i in range(len(full_list) - n, -1, -1):
                if full_list[i : i + n] == sub_list:
                    return i
            return -1

        end_pos = find_subsequence(gen_token_ids, answer_tag_ids)
        
        target_indices = []
        if end_pos != -1:
            # Check tokens before </answer> (e.g. "yes", "\n")
            target_indices = [end_pos - 1, end_pos - 2]
        else:
            # If the stop string was stripped by vLLM, the target tokens are at the very end
            target_indices = [len(gen_token_ids) - 1, len(gen_token_ids) - 2]

        for t_idx in target_indices:
            if t_idx < 0 or t_idx >= len(gen_logprobs): continue
            logprobs_dict = gen_logprobs[t_idx]
            
            if yes_token_id in logprobs_dict or no_token_id in logprobs_dict:
                    yes_obj = logprobs_dict.get(yes_token_id)
                    yes_lp = yes_obj.logprob if hasattr(yes_obj, 'logprob') else (yes_obj if yes_obj is not None else -100.0)
                    
                    no_obj = logprobs_dict.get(no_token_id)
                    no_lp = no_obj.logprob if hasattr(no_obj, 'logprob') else (no_obj if no_obj is not None else -100.0)
                    
                    return float(get_score_from_yes_no(yes_lp, no_lp))
    except Exception as e:
        # print(f"Error in get_score_from_vllm_output: {e}")
        pass
        
    return -1.0


def process_inputs_vllm(messages, max_length, suffix_tokens, tokenizer):
    """Prepares inputs for VLLM by tokenizing and creating TokensPrompt objects."""
    messages = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    messages = [ele[:max_length] + suffix_tokens for ele in messages]
    messages = [TokensPrompt(prompt_token_ids=ele) for ele in messages]
    return messages

def compute_logits_vllm(model, messages, sampling_params, true_token, false_token, think=False):
    """Computes scores using VLLM model.generate."""
    outputs = model.generate(messages, sampling_params, use_tqdm=False)
    scores = []
    thinks = []
    for i in range(len(outputs)):
        cur_scores=[]
        for rollout in outputs[i].outputs:
            cur_think=None
            if think:
                my_tuple=rollout.text.split('</think>')
                if len(my_tuple)>1:
                    cur_think = (my_tuple[0].strip(),my_tuple[1].strip())
                else:
                    cur_think = (my_tuple[0].strip(), None)

                final_logits = rollout.logprobs[-2]
            else:
                final_logits = rollout.logprobs[-1]
            yes_logprob = -10 if true_token not in final_logits else final_logits[true_token].logprob
            no_logprob = -10 if false_token not in final_logits else final_logits[false_token].logprob
            
            score = get_score_from_yes_no(yes_logprob, no_logprob)
            cur_scores.append(score)

        score = np.median(cur_scores).tolist()
        if cur_think:
            thinks.append(cur_think)
        scores.append(score)
    return scores, thinks


def logits_to_01_score(logits: list) -> float:
    n = len(logits)
    target_scores = [i / (n - 1) for i in range(n)]

    max_logit = max(logits)
    exp_vals = [math.exp(x - max_logit) for x in logits]
    sum_exp = sum(exp_vals)
    probs = [val / sum_exp for val in exp_vals]
    final_score = sum(p * s for p, s in zip(probs, target_scores))
    return final_score

def compute_reason_vllm(model, messages, sampling_params, using_tokens, suffix_anwser, think=False):
    """Computes scores using VLLM model.generate based on the 2nd to last token."""
    outputs = model.generate(messages, sampling_params, use_tqdm=False)
    scores = []
    thinks=[]
    suffix_len=len(suffix_anwser)+2
    pattern = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.S)

    for i in range(len(outputs)):
        cur_scores=[]
        for rollout in outputs[i].outputs:
            generated_logprobs = outputs[i].outputs[0].logprobs

            gen_text = outputs[i].outputs[0].text
            match = pattern.search(gen_text)
            if match:
                cur_think=(gen_text, match.group(1))
            else:
                cur_think=(gen_text, None)

            if generated_logprobs and len(generated_logprobs) >= suffix_len:
                final_logits = generated_logprobs[-suffix_len]
                used_logprobs = []
                for used in using_tokens:
                    used_logprob = -100 if used not in final_logits else final_logits[used].logprob
                    used_logprobs.append(used_logprob)
                if len(using_tokens)==2: # yes, no
                    score = get_score_from_yes_no(used_logprobs[0], used_logprobs[1])
                else:   # 0/1/2/3
                    score = logits_to_01_score(used_logprobs)
            else:
                score = -1.
            cur_scores.append(score)
        score = np.median(cur_scores).tolist()
        thinks.append(cur_think)
        scores.append(score)
    return scores, thinks
