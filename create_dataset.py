from datasets import load_dataset, Dataset, concatenate_datasets
import toml
import json
import argparse
import os
import sys
from utils.tools import str2bool, deal_example, majority_voting, read_jsonl
judge_mapping_4levels = {"excellent": 1.0, "good": 0.6666667, "fair": 0.3333333, "bad": 0.0}
import random

def create_pointwise_dataset(data_type, body_key="body", label_key="label", query_features=None, docs_features=None):
    input_jsonl_path = f"./datasets/{data_type}.jsonl"
    if "msmarco" in data_type:
        dataset_orig = load_dataset("Tevatron/msmarco-passage", split="train")
        
        # Generator to expand one query with multiple passages into individual (query, doc, label) pairs
        def msmarco_generator():
            for example in dataset_orig:
                query = example['query']
                
                # Yield positive passages
                for pos in example['positive_passages']:
                    yield {
                        'query': query, 
                        'title': pos['title'],
                        'url': "",
                        body_key: pos['text'], 
                        label_key: 1.0
                    }
                    
                # Yield negative passages (sample up to 19 negatives to balance)
                neg_passages = example['negative_passages']
                random.shuffle(neg_passages)
                for neg in neg_passages[:19]:
                    yield {
                        'query': query, 
                        'title': neg['title'],
                        'url': "",
                        body_key: neg['text'], 
                        label_key: 0.0
                    }
                    
        dataset = Dataset.from_generator(msmarco_generator)
        
        def add_prefix(example):
            example = deal_example(example, prompt, body_key, query_features=query_features, docs_features=docs_features)
            example['ground_truth'] = example[label_key]
            return example

    elif "hardqa" in data_type:
        dataset = read_jsonl(input_jsonl_path)
        def add_prefix(example):
            example = {"prompt": example['query'], 'ground_truth':example.get('ground_truth',[])}
            return example
    else:
        dataset = read_jsonl(input_jsonl_path)
        def add_prefix(example):
            example = deal_example(example, prompt, body_key, query_features=query_features, docs_features=docs_features)
            example['ground_truth'] = example[label_key]
            return example
    dataset = dataset.map(add_prefix, remove_columns=list(set(dataset.column_names)-set(["query", "ground_truth", "prompt"])), num_proc=24)
    dataset = dataset.filter(lambda x: isinstance(x['ground_truth'], (int, float)) and 0.0 <= x['ground_truth'] <= 1.0, num_proc=24)
    print(dataset[0])
    print(dataset)
    return dataset

def create_eval_dataset(eval_path, body_key="passage", query_features=None, docs_features=None):
    print("==========Create Eval Dataset============")
    dataset = load_dataset('json', data_files=eval_path, split='train')
    def add_prefix(example):
        example = deal_example(example, prompt, body_key, query_features=query_features, docs_features=docs_features)
        return example
    dataset = dataset.map(add_prefix, num_proc=24)
    print(dataset)
    return dataset

def regist_dataset(args):
    args.body_key="passage"

    if "listgpt" in data_type or "workflow" in data_type:
        args.label_key="llm_label"
    elif "scored" in data_type:
        args.label_key="heuristic_score"
    else: 
        args.label_key="label"

    return args

# python create_dataset.py
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Creating Dataset Argparse')
    parser.add_argument('--data_type','-d', type=str, default = "msmarco,newhuman_train", help="the dataset, woevidence or curation or wa-relevance")
    parser.add_argument('--rank_type','-r', type=str, default = "pointwise", help="the model training method, pointwise or setwise")
    parser.add_argument('--prompt','-p', type=str, default = "_v2", help="what's version of prompt")
    parser.add_argument('--eval_path','-e', type=str, default = "coverage_plus")
    parser.add_argument('--query_features','-qf', type=str, default = "")
    parser.add_argument('--docs_features','-df', type=str, default = "")
    args = parser.parse_args()

    rank_type,data_type = args.rank_type, args.data_type
    mixname=data_type
    prompt = toml.load(f'./prompts/prompt_pointwise{args.prompt}.toml')

    data_types = [data_type]
    if ',' in data_type:
        data_types = data_type.split(',')

    query_features = args.query_features.split(',')
    docs_features = args.docs_features.split(',')

    mix_data = []
    for data_type in data_types:
        args = regist_dataset(args)
        dataset = create_pointwise_dataset(data_type, body_key=args.body_key, label_key=args.label_key, query_features=query_features, docs_features=docs_features)

        dataset = dataset.add_column(name="data_type", column=[data_type]*len(dataset))
        dataset.save_to_disk(f"./datasets/{data_type}-{rank_type}-sft")
        mix_data.append(dataset)
    if len(mix_data)>1:
        mix_data = concatenate_datasets(mix_data).shuffle(seed=42)
        mix_data.save_to_disk(f"./datasets/{mixname}-{rank_type}-sft")
        print(f"==========Mix data information from {data_types} =============")

    if len(args.eval_path)>0:
        # create eval dataset
        eval_dataset=create_eval_dataset(f"./datasets/{args.eval_path}.jsonl", query_features=query_features, docs_features=docs_features)
        eval_dataset.save_to_disk(f"./datasets/{args.eval_path}-eval")

