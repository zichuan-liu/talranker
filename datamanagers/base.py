
import torch
from dataclasses import dataclass
from datasets import Dataset
from typing import List, Dict, Any
from collections import defaultdict
from torch.utils.data import Dataset as DS
import random

def formatted_prompt(dataset, tokenizer,
                    max_token_len=2048,
                    suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    return_tensors=False):
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)

    def format_pointwise_prompt(example):
        feature = {
            "query": "",
            "prompt": "",
            "label": None
        }

        message = example['prompt']
        formatted_text = tokenizer.apply_chat_template(message, add_generation_prompt=False, tokenize=False)
        main_text_token_ids = tokenizer(formatted_text, truncation=True, max_length=max_token_len-len(suffix_tokens)-1, add_special_tokens=False)['input_ids']
        formatted_text = tokenizer.decode(main_text_token_ids)
        formatted_text = formatted_text+suffix
        feature["prompt"]=formatted_text
        feature["query"]=example['query']

        if "ground_truth" in example:
            feature["label"] = example['ground_truth']

        if return_tensors:
            tokenized_inputs = tokenizer(formatted_text, truncation=True, max_length=max_token_len)
            tokenized_inputs["label"] = feature["label"]
            return tokenized_inputs
        return feature
        
    formatted_dataset = dataset.map(format_pointwise_prompt, num_proc=24)
    if return_tensors:
        formatted_dataset.set_format(type='torch')
    return formatted_dataset

def pointwise_dataset(pointwise_data, sampling_num=10):
    """
    Args:
        pointwise_data: A list of dictionaries, where each dict is like
                        {'query': str, 'prompt': str, 'label': float}
    Groups prompt_list by query."""
    grouped = defaultdict(list)
    for item in pointwise_data:
        query = item['query']
        grouped[query].append({
            'prompt': item['prompt'],
            'label': item['label']
        })
    transformed_data = [
        {'query': query, 'prompt_list': random.sample(prompt_list, min(sampling_num, len(prompt_list)))}
        for query, prompt_list in grouped.items()
    ]
    return Dataset.from_list(transformed_data)

class PromptDataset(DS):
    def __init__(self, sessions_data):
        self.samples = []
        session_id_counter = 0
        for session in sessions_data:
            for s in session["prompt_list"]:
                self.samples.append({
                    "prompt": s["prompt"],
                    "label": s["label"],
                    "session_id": session_id_counter
                })
            session_id_counter += 1

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

@dataclass
class TrainingDataCollator:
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
        self.session_id = 0
        self.return_tensors = return_tensors

    def __call__(self, sessions):
        features = {
            "texts": [],
            "session_ids": [],
            "labels": []
        }
        for session in sessions:
            # query = session["query"]
            for s in session["prompt_list"]:
                features["texts"].append(s["prompt"])
                features["session_ids"].append(self.session_id)
                features["labels"].append(s["label"])
            self.session_id += 1

        batch = self.tokenizer(
            features["texts"],
            truncation=True,
            padding=self.padding,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
        )
        batch["session_ids"] = torch.tensor(features["session_ids"])
        batch["labels"] = torch.tensor(features["labels"])

        return batch

@dataclass
class EvalDataCollator:
    def __init__(
        self,
        tokenizer,
        max_length=None,
        padding="longest",
        return_tensors="pt"
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.return_tensors = return_tensors
        self.padding = padding

    def __call__(self, features):
        texts = []
        for feature in features:
            formatted_text = feature['prompt']
            texts.append(formatted_text)

        batch = self.tokenizer(
            texts,
            truncation=True,
            padding=self.padding,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
        )
        return batch
