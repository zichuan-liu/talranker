
import torch
import os
import sys
import json
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from argparse import Namespace

def trainer_selection(args, model, tokenizer, training_dataset, eval_dataset=None, data_collator=None, eval_collator=None):
    if args.is_hf:
        if args.rank_type=="pointwise":
            from trainers.pointwise_trainer import PointwiseRankingTrainer
            from transformers import TrainingArguments
            training_args = TrainingArguments(
                output_dir=f"./checkpoints/{args.output_dir}",
                bf16=args.use_bf16,
                fp16=args.use_fp16,
                learning_rate=args.learning_rate,
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                gradient_checkpointing=args.gradient_checkpointing,
                num_train_epochs=args.epoch,
                # max_steps=args.max_steps,
                max_grad_norm=1.0,
                dataloader_num_workers=8,
                weight_decay=0.001,
                warmup_ratio=0.01, 
                logging_steps=10,
                save_strategy="steps",
                save_steps=200,
                save_total_limit=5,              
                logging_dir=f'logs/{args.output_dir}',
                report_to='none',
                **({"deepspeed": f'./configs/ds_zero{args.zero}_config.json'} if torch.cuda.is_available() and args.is_ds else {}),
                remove_unused_columns=False,
            )
            trainer = PointwiseRankingTrainer(
                model=model,
                tokenizer=tokenizer,
                args=training_args,
                train_dataset=training_dataset,
                eval_dataset=eval_dataset,
                data_collator=data_collator,
                eval_collator=eval_collator,
                loss_type=args.loss_type,
                mse_weight=args.mse_weight,
                kl_weight=args.kl_weight
            )
        elif args.rank_type=="searchwise":
            from trainers.rerank_trainer import SearchTrainer
            from trl import GRPOConfig
            training_args = GRPOConfig(
                output_dir=f"./checkpoints/{args.output_dir}",
                learning_rate=args.learning_rate,
                per_device_train_batch_size=args.batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                gradient_checkpointing=args.gradient_checkpointing,
                num_train_epochs=args.epoch,
                # max_steps=args.max_steps,
                max_grad_norm=1.0,
                logging_steps=1,
                bf16=args.use_bf16,
                fp16=args.use_fp16,
                report_to='none',
                num_generations=8,
                max_completion_length=1600,
                # max_prompt_length=args.max_length,
                save_strategy="steps",
                save_steps=100,
                save_total_limit=2,
                beta=0.1,
                temperature=1.0,
                logging_dir=f'logs/{args.output_dir}',
                remove_unused_columns=False,
                **({"deepspeed": f'./configs/ds_zero{args.zero}_config.json'} if torch.cuda.is_available() and args.is_ds else {}),
            )
            training_args.distributed_state.distributed_type == "DEEPSPEED" if args.is_ds else training_args.distributed_state.distributed_type
            
            trainer = SearchTrainer(
                model=model,
                tokenizer=tokenizer,
                reward_funcs=[],
                args=training_args,
                train_dataset=training_dataset,
                eval_dataset=eval_dataset,
                eval_collator=eval_collator,
                hop_penalty=args.kl_weight,
                generation_backend=args.generation_backend,
            )
        else:
            from trl import SFTConfig, SFTTrainer
            training_args = SFTConfig(
                output_dir=f"./checkpoints/{args.output_dir}",
                max_length=args.max_token_len,
                bf16=args.use_bf16,
                fp16=args.use_fp16,
                learning_rate=args.learning_rate,
                logging_steps=10,
                per_device_train_batch_size=args.batch_size,
                logging_dir=f'logs/{args.output_dir}',
                report_to='none',
                gradient_checkpointing=args.gradient_checkpointing,
                packing=True,
                dataset_num_proc=40,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                num_train_epochs=args.epoch,
                # max_steps=args.max_steps,
                dataset_text_field="text",
                **({"deepspeed": f'./configs/ds_zero{args.zero}_config.json'} if torch.cuda.is_available() and args.is_ds else {}),
            )
            trainer = SFTTrainer(
                model=model,
                args=training_args,
                train_dataset=training_dataset,
            )
    # print(training_args)
    return trainer
