import os
import argparse
from datasets import load_from_disk
os.environ['NCCL_DEBUG'] = 'WARN'
import torch
from trainers.selector import trainer_selection
from utils.tools import str2bool, select_suffix
from utils.model_builder import build_model, build_tokenizer
from datamanagers.base import formatted_prompt, EvalDataCollator

def datamanager_selection(formatted_dataset, tokenizer, loss_type="mse", rank_type="pointwise", max_length=2048):
    if rank_type=="pointwise":
        from datamanagers.base import pointwise_dataset, TrainingDataCollator
        formatted_dataset = pointwise_dataset(formatted_dataset)
        datacollator = TrainingDataCollator(tokenizer=tokenizer, max_length=max_length)
    else:
        datacollator=None
    return formatted_dataset, datacollator

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training Type Argparse')
    parser.add_argument('--data_type','-d', type=str, default = "curation", help="the dataset, msmarco-passage or woevidence or wa-relevance")
    parser.add_argument('--rank_type','-r', type=str, default = "pointwise", help="the model training method, pointwise or setwise")
    parser.add_argument('--model_name','-m', type=str, default = "Qwen/Qwen3-8B", help="a model for finetuning")
    parser.add_argument('--max_length','-l', type=int, default=1024, help="training max token len")
    parser.add_argument("--loss_type",'-t', type=str, default="ce", help="The loss type for finetuning, current supporting hinge, mse, ce, and pairwise") 
    parser.add_argument("--mse_weight",'-w', type=float, default=0.0, help="When training with loss_type, a weight is fitted to the label using MSE regression") 
    parser.add_argument("--kl_weight",'-kl', type=float, default=0.01, help="When training with loss_type, a weight is fitted to the label using KL regression") 
    parser.add_argument("--zero",'-z', type=str, default=3, help="Zero Stage Optimization") 
    parser.add_argument("--upload_checkpoint_to_conductor",'-u', type=str2bool, default=False, help="do not upload checkpoint if run locally") 
    parser.add_argument("--conductor_path", type=str, default="s3://finetuned/yes-no/") 
    parser.add_argument("--max_steps", '-ms', type=int, default=-1, help="max steps, use small number for local run, -1 for production") 
    parser.add_argument("--local_rank", type=int, default=-1, help="Used by deepspeed for multi-gpu training") 
    
    parser.add_argument("--is_hf", type=str2bool, default=True) 
    parser.add_argument("--batch_size", '-bs', type=int, default=1) 
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8) 
    parser.add_argument("--epoch", type=int, default=1) 
    parser.add_argument("--learning_rate", "-lr", type=float, default=5e-6) 
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=True)
    parser.add_argument("--is_cls", type=str2bool, default=False)
    parser.add_argument("--is_lora", type=str2bool, default=True)
    parser.add_argument('--eval_path','-e', type=str, default = "", help="coverage_plus or coverage")
    #searchwise:
    parser.add_argument('--generation_backend','-b', type=str, default = "hf", help="hf or vllm")
    args = parser.parse_args()
    args.attn_impl, args.dtype, args.use_bf16, args.use_fp16, args.is_ds = "flash_attention_2", torch.bfloat16, True, False, True

    if args.mse_weight>0 and args.loss_type!="mse":
        args.loss_type += f'-mse{args.mse_weight}'
    args.output_dir = f"{args.model_name}/SFT-{args.rank_type}-{args.data_type}-{args.loss_type}/"
    print(args)

    dataset = load_from_disk(f"./datasets/{args.data_type}-{args.rank_type}-sft")
    if args.max_steps>1:
        print(dataset)
        dataset=dataset.select(range(args.max_steps))

    think_mode=True if args.rank_type=="reasonwise" else False

    suffix = select_suffix(args.model_name, thinking=think_mode)
    tokenizer = build_tokenizer(args.model_name)

    if args.rank_type!="searchwise":
        formatted_dataset = formatted_prompt(dataset, tokenizer, args.max_length, suffix, return_tensors=False)
        formatted_dataset, datacollator = datamanager_selection(formatted_dataset, tokenizer, args.loss_type, args.rank_type, args.max_length)
    else:
        formatted_dataset, datacollator = dataset, None

    model = build_model(args.model_name, tokenizer, attn_impl=args.attn_impl, dtype=args.dtype, is_ds=args.is_ds,
                         is_hf=args.is_hf, gradient_checkpointing=args.gradient_checkpointing, is_cls=args.is_cls, is_lora=args.is_lora)
    # eval
    try:
        eval_dataset = load_from_disk(f"./datasets/{args.eval_path}-eval")
        eval_dataset = formatted_prompt(eval_dataset, tokenizer, args.max_length, suffix, return_tensors=False)#.select(range(500))
        eval_collator = EvalDataCollator(tokenizer=tokenizer, max_length=args.max_length)
    except:
        print("=======No found the evalset, set it as None!=========")
        eval_dataset,eval_collator=None,None

    trainer = trainer_selection(args, model, tokenizer, formatted_dataset, data_collator=datacollator, eval_dataset=eval_dataset, eval_collator=eval_collator)
    trainer.train()
