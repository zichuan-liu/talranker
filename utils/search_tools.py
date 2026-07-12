import re
import torch
import transformers
from typing import List, Optional
import json

curr_eos = [151645, 151643]
rethink_prompt = "\nMy action is not correct. Let me rethink.\n<reasoning>"
target_sequences = ["</tool_call>", "</answer>", "</tool_call>\n", " </tool_call>\n", "</tool_call>\n\n", " </tool_call>\n\n"]

# --- Search Engine Registry ---
subquery_prompt="A list of only one simple query you want to search for comprehensive information retrieval. e.g., ['searched query']"

Perplexity_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "perplexity",
        "description": "perplexity for high-quality results",
        "parameters": {
            "type": "object",
            "properties": {
                "query_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": subquery_prompt
                }
            },
            "required": ["query_list"],
        },
    },
}

DDG_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "ddg",
        "description": "ddg web search for quick search",
        "parameters": {
            "type": "object",
            "properties": {
                "query_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": subquery_prompt
                }
            },
            "required": ["query_list"],
        },
    },
}

SEARCH_TOOLS=[Perplexity_SEARCH_SCHEMA]

def get_query(text):
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        clean_query = matches[-1].replace("\n", "")
        clean_query = clean_query.strip()
        return clean_query
    else:
        return None

def parse_queries(raw: str) -> tuple[str, List[str]]:
    default_e=SEARCH_TOOLS[0]["function"]["name"]
    try:
        p = json.loads(raw)
        engine = p.get("name", p.get("function", default_e))
        args = p.get("arguments", p.get("parameters", {}))
        query_list=p.get("query_list", [])
        return engine, args.get("query_list", query_list)
    except Exception:
        pass
    return default_e, []


def extract_answer(text: str) -> str:
    """Extracts content from the last <answer> tag."""
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return ""

def join_docs_to_string(doc_list: list, doc_features="url,title", doc_separator: str = "\n\n", return_list=False) -> str:
    if len(doc_list)>0 and isinstance(doc_list[0],str):
        return "\n".join(doc_list)
    feature_list = [feat.strip() for feat in doc_features.split(",")]
    doc_strings = []
    for idx, doc in enumerate(doc_list, 1):
        single_doc_parts = []
        single_doc_parts.append(f"=== Doc {idx} ===")
        for feat in feature_list:
            feat_content = doc.get(feat, "")
            if feat_content=="":
                continue
            single_doc_parts.append(f"<{feat.upper()}>: {feat_content}")
        doc_strings.append("\n".join(single_doc_parts))
    if return_list:
        return doc_strings
    full_string = doc_separator.join(doc_strings)
    return "\n"+full_string+"\n"

class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer, extra_eos_tokens=None):
        self.target_ids = [tokenizer.encode(target_sequence, add_special_tokens=False) for target_sequence in target_sequences]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self._tokenizer = tokenizer
        self.done_tracker = None
        self.extra_eos_tokens = extra_eos_tokens if extra_eos_tokens else []

    def __call__(self, input_ids, scores, **kwargs):
        # input_ids: (batch_size, seq_len)
        batch_size = input_ids.shape[0]
        if self.done_tracker is None or len(self.done_tracker) != batch_size:
            self.done_tracker = [False] * batch_size

        # Move targets to device once (or every time, overhead is small for small list)
        targets = [torch.as_tensor(target_id, device=input_ids.device) for target_id in self.target_ids]
        
        for i in range(batch_size):
            if self.done_tracker[i]:
                continue
            
            # Check if this sequence has hit any target
            hit_target = False
            for j, target in enumerate(targets):
                if input_ids.shape[1] >= self.target_lengths[j]:
                    if torch.equal(input_ids[i, -self.target_lengths[j]:], target):
                        hit_target = True
                        break
            
            # Check for standard EOS tokens if not already hit target
            if not hit_target:
                last_token = input_ids[i, -1].item()
                if last_token == self._tokenizer.eos_token_id or last_token in self.extra_eos_tokens:
                    hit_target = True

            if hit_target:
                self.done_tracker[i] = True

        return all(self.done_tracker)

def truncate_to_max_tokens(tokenizer, results_str, max_tokens=3000):
    encoded = tokenizer.encode(
        results_str,
        add_special_tokens=False,
        return_tensors=None,
        truncation=False,
    )
    
    if len(encoded) <= max_tokens:
        return results_str
    
    truncated_ids = encoded[:max_tokens]
    truncated_str = tokenizer.decode(
        truncated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=True
    )
    
    return truncated_str
