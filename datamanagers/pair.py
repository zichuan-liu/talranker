
import torch
from dataclasses import dataclass
from datasets import Dataset
from typing import List, Dict, Any
from collections import defaultdict
from torch.utils.data import Dataset as DS

def formatted_prompt(dataset, tokenizer,
                    max_token_len=2048,
                    suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    return_tensors=False):
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)

    def format_pointwise_prompt(example):
        feature = {
            "query": "",
            "prompt": "",
            "prompt2": "",
            "label": None
        }

        message = example['prompt']
        formatted_text = tokenizer.apply_chat_template(message, add_generation_prompt=False, tokenize=False)
        main_text_token_ids = tokenizer(formatted_text, truncation=True, max_length=max_token_len-len(suffix_tokens)-1, add_special_tokens=False)['input_ids']
        formatted_text = tokenizer.decode(main_text_token_ids)
        formatted_text = formatted_text+suffix
        feature["prompt"]=formatted_text


        message = example['prompt2']
        formatted_text = tokenizer.apply_chat_template(message, add_generation_prompt=False, tokenize=False)
        main_text_token_ids = tokenizer(formatted_text, truncation=True, max_length=max_token_len-len(suffix_tokens)-1, add_special_tokens=False)['input_ids']
        formatted_text = tokenizer.decode(main_text_token_ids)
        formatted_text = formatted_text+suffix
        feature["prompt2"]=formatted_text

        feature["query"]=example['query']

        if "ground_truth" in example:
            feature["label"] = float(example['ground_truth'])
        return feature
        
    formatted_dataset = dataset.map(format_pointwise_prompt, num_proc=24)
    if return_tensors:
        formatted_dataset.set_format(type='torch')
    return formatted_dataset

class PromptDataset(DS):
    def __init__(self, sessions_data):
        self.samples = []
        session_id_counter = 0
        for s in sessions_data:
            self.samples.append({
                "prompt": s["prompt"],
                "prompt": s["prompt2"],
                "label": s["label"],
                "session_id": session_id_counter
            })
            session_id_counter += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

@dataclass
class TrainingFlatDataCollator:
    def __init__(
        self,
        tokenizer,
        max_length=None,
        padding="longest",
        return_tensors="pt"
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding = padding
        self.return_tensors = return_tensors

    def __call__(self, features):
        prompts = [f["prompt"] for f in features]
        labels = [f["label"] for f in features]
        session_ids = [f["session_id"] for f in features]

        batch = self.tokenizer(
            prompts,
            truncation=True,
            padding=self.padding,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
        )
        batch["labels"] = torch.tensor(labels)
        batch["session_ids"] = torch.tensor(session_ids)
        return batch
