from transformers import Trainer
from transformers import AutoModelForCausalLM, AutoConfig
import torch
import torch.nn.functional as F
import os
import copy
import sys
from tqdm import tqdm
from collections import defaultdict
import numpy as np
from typing import Any, Dict, List, Optional, Union
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from utils.scoring import get_score, get_score_from_yes_no

class PointwiseRankingTrainer(Trainer):
    def __init__(self, *args,
                    loss_type = "mse",
                    margin: float = 1.0,
                    mse_weight: float = 0.0,
                    sft_loss_weight: float = 0.0,
                    kl_weight: float = 0.0,
                    eval_collator=None,
                    **kwargs
    ):
        super().__init__(*args, **kwargs)
        if kl_weight>0:
            model_name = self.model.config._name_or_path
            self.ref_model = self._init_ref_model(model_name)

        self.yes_token_id = self.tokenizer.encode("yes", add_special_tokens=False)[0]
        self.no_token_id = self.tokenizer.encode("no", add_special_tokens=False)[0]
        self.margin: float = margin
        self.loss_type = loss_type
        self.mse_weight = mse_weight
        self.kl_weight = kl_weight
        self.sft_loss_weight = sft_loss_weight
        self.eval_collator = eval_collator
        self.other_loss_weight=0.1
        self._custom_loss_tracker = defaultdict(float)
        self._custom_loss_steps = 0
        if self.eval_dataset!=None:
            self.eval_dataloader = self.get_eval_dataloader(self.eval_dataset)

        print(f"--- PointwiseRankingTrainer Initialized ---")
        print(f"Token ID for 'yes': {self.yes_token_id}")
        print(f"Token ID for 'no': {self.no_token_id}")
        print(f"Loss Type: Using {self.loss_type}")
        print(f"Loss Margin: {self.margin}")
        print(f"mse_weight: {self.mse_weight}")
        print(f"other_loss_weight: {self.other_loss_weight}")
        print(f"kl_weight: {self.kl_weight}")
        print(f"SFT Loss Weight: {self.sft_loss_weight}")
        print(f"-----------------------------------------")
    def _init_ref_model(self, model_path):
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map=None,
            cache_dir=None,
        )

        for param in ref_model.parameters():
            param.requires_grad = False
            param.grad = None
        ref_model.eval()
        if getattr(self, "is_deepspeed_enabled", False):
            import deepspeed
            print("Wrapping reference model with DeepSpeed ZeRO-3 engine...")
            ds_config = self.args.hf_deepspeed_config.config
            ref_ds_config = copy.deepcopy(ds_config)
            ref_ds_config.pop("optimizer", None)
            ref_ds_config.pop("scheduler", None)
            
            ref_model, *_ = deepspeed.initialize(
                model=ref_model,
                config=ref_ds_config
            )
        else:
            ref_model = ref_model.to(self.args.device)
            
        return ref_model
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = {k: (v.to(self.args.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # 1. Forward Pass
        labels = inputs.pop("labels", None)
        outputs = model(**inputs)
        logits = outputs.logits
        scores = get_score(logits, self.yes_token_id, self.no_token_id)
        
        loss_dict = {}

        # 2. Base Ranking Loss
        if self.loss_type == "ce":
            labels_float = labels.to(torch.float32).view(-1)
            
            # Use get_score as requested
            scores_float = scores.to(torch.float32).view(-1)
            
            # [CRITICAL STABILITY FIX]: Clamp scores to prevent log(0) -> Inf/NaN
            # get_score applies sigmoid, which can output exactly 0.0 or 1.0 under float precision.
            # We clip it to [1e-7, 1.0 - 1e-7] so BCE never explodes.
            eps = 1e-7
            scores_float = torch.clamp(scores_float, min=eps, max=1.0 - eps)
            
            loss = F.binary_cross_entropy(scores_float, labels_float)
            loss_dict["ce_loss"] = loss.item()

            if self.mse_weight > 0:
                mse_loss = F.mse_loss(scores.view(-1), labels.view(-1))
                loss_dict["mse_aux_loss"] = mse_loss.item()
                loss = self.mse_weight * mse_loss + (1 - self.mse_weight) * loss

        elif self.loss_type == "mse":
            loss = F.mse_loss(scores.view(-1), labels.view(-1))
            loss_dict["mse_loss"] = loss.item()

        elif "hinge" in self.loss_type:
            labels_list = labels.tolist()
            session_ids = inputs["session_ids"].long().tolist()
            batch_size = len(labels_list) 
            margin_matrix = np.zeros([batch_size, batch_size])
            mask_matrix = np.zeros([batch_size, batch_size])
            for i in range(batch_size):
                for j in range(batch_size):
                    if session_ids[i] == session_ids[j] and labels_list[i] > labels_list[j]:
                        mask_matrix[i][j] = 1
                        margin_matrix[i][j] = labels_list[i] - labels_list[j]
            margin_tensor = torch.tensor(margin_matrix, device=logits.device, dtype=logits.dtype)
            mask_tensor = torch.tensor(mask_matrix, device=logits.device, dtype=logits.dtype)
            logits_diff = scores.unsqueeze(0) - scores.unsqueeze(1)
            loss = torch.maximum(torch.zeros_like(logits_diff), logits_diff + margin_tensor) * mask_tensor
            loss = torch.sum(loss) / max(torch.sum(mask_tensor), 1.0)
            loss_dict["hinge_loss"] = loss.item()

            if self.mse_weight > 0:
                mse_loss = F.mse_loss(scores.view(-1), labels.view(-1))
                loss_dict["mse_aux_loss"] = mse_loss.item()
                loss = self.mse_weight * mse_loss + (1 - self.mse_weight) * loss

        elif "pairwise" in self.loss_type:
            batch_size = inputs["input_ids"].size(0)
            if batch_size % 2 != 0:
                raise ValueError("Batch size must be even for pairwise loss.")
            
            half_batch_size = batch_size // 2
            positive_scores = scores[:half_batch_size]
            negative_scores = scores[half_batch_size:]
            target = torch.ones_like(positive_scores)
            
            loss = F.margin_ranking_loss(positive_scores, negative_scores, target, margin=self.margin)
            loss_dict["pairwise_loss"] = loss.item()

            if self.mse_weight > 0 and labels is not None:
                original_pos_scores = labels[:, 0]
                last_token_logits = logits[:, -1, :]
                yes_logits = last_token_logits[:, self.yes_token_id]
                no_logits = last_token_logits[:, self.no_token_id]
                yes_logits_pos = yes_logits[:half_batch_size]
                no_logits_pos = no_logits[:half_batch_size]
                
                mse_loss = self._mse(yes_logits_pos, no_logits_pos, original_pos_scores)
                loss_dict["mse_aux_loss"] = mse_loss.item()
                loss = self.mse_weight * mse_loss + (1 - self.mse_weight) * loss

        else:
            loss = outputs.get("loss", torch.tensor(0.0, device=logits.device))
            loss_dict["base_loss"] = loss.item()

        # 3. Common Auxiliary Losses
        if self.sft_loss_weight > 0:
            sft_loss = self._sft(inputs, logits)
            loss_dict["sft_loss"] = sft_loss.item()
            loss = loss + self.sft_loss_weight * sft_loss

        if self.kl_weight > 0:
            kl_loss = self._kl(inputs, logits)
            loss_dict["kl_loss"] = kl_loss.item()
            loss = loss + self.kl_weight * kl_loss

        if self.other_loss_weight > 0:
            last_token_logits = logits[:, -1, :]
            probs = F.softmax(last_token_logits, dim=-1)
            mask_other = torch.ones_like(probs, device=logits.device)
            mask_other[:, self.yes_token_id] = 0.0
            mask_other[:, self.no_token_id] = 0.0
            other_probs_sum = (probs * mask_other).sum(dim=-1)
            other_loss = other_probs_sum.mean()
            loss_dict["other_loss"] = other_loss.item()
            loss = loss + self.other_loss_weight * other_loss

        loss_dict["total_loss"] = loss.item()
        
        # Accumulate metrics for built-in logging
        for k, v in loss_dict.items():
            self._custom_loss_tracker[k] += v
        self._custom_loss_steps += 1

        # [CRITICAL FIX] Overwrite the model's internal loss so the Trainer's built-in 
        # progress bar and loggers use EXACTLY our computed total_loss.
        if "loss" in outputs:
            loss_dict["hf_auto_loss"] = outputs.loss.item()
        outputs.loss = loss

        # Attach to outputs in case you need them for custom W&B logging later
        outputs.loss_dict = loss_dict
        
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        """
        Override the default Trainer log method to inject our custom auxiliary losses.
        This ensures they appear natively in the progress bar, console, and W&B/TensorBoard.
        """
        if hasattr(self, "_custom_loss_steps") and self._custom_loss_steps > 0:
            for k, v in self._custom_loss_tracker.items():
                # Average the accumulated metric over the number of steps since last log
                logs[k] = v / self._custom_loss_steps
            
            # Reset tracker
            self._custom_loss_tracker.clear()
            self._custom_loss_steps = 0

        # Pass start_time if it exists in the superclass signature (newer transformers versions)
        if start_time is not None:
            super().log(logs, start_time=start_time)
        else:
            super().log(logs)
    def _mse(self, yes_logits, no_logits, labels):
        scores = get_score_from_yes_no(yes_logits, no_logits)
        mse_loss= F.mse_loss(scores, labels)
        return mse_loss


    def _kl(self, inputs, logits):
        with torch.no_grad():
            ref_outputs = self.ref_model(**inputs)
            ref_logits = ref_outputs.logits

        active_log_probs = F.log_softmax(logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)
        
        # Calculate token-wise KL divergence, shape: (batch_size, seq_len)
        kl = F.kl_div(
            active_log_probs, 
            ref_probs, 
            reduction="none"
        ).sum(dim=-1)
        
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            kl_mask = attention_mask.clone().to(kl.dtype)
            
            # Find the last valid token index for each sequence in the batch
            last_valid_indices = attention_mask.cumsum(dim=1).argmax(dim=1)
            batch_indices = torch.arange(kl_mask.size(0), device=kl_mask.device)
            
            # Exclude the last valid token from KL penalty. 
            # We want the model to diverge from ref_model here to predict 'yes' or 'no' based on labels.
            kl_mask[batch_indices, last_valid_indices] = 0.0
            
            kl = kl * kl_mask
            kl_loss = kl.sum() / kl_mask.sum().clamp(min=1.0)
        else:
            kl_loss = kl[:, :-1].mean()
            
        return kl_loss

    def _sft(self, inputs, logits):
        sft_labels = inputs["input_ids"].clone()
        sft_masks = inputs["attention_mask"].clone()
        sft_labels[sft_masks == 0] = -100
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = sft_labels[..., 1:].contiguous()

        if (shift_labels != -100).sum() == 0:
            print("🚨 ALERT: SFT loss has zero valid labels in this batch! Returning loss 0.0 to avoid NaN.")
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        loss_fct = torch.nn.CrossEntropyLoss()
        sft_loss = loss_fct(shift_logits.view(-1, self.model.config.vocab_size), shift_labels.view(-1))
        if torch.isnan(sft_loss):
            print("="*50)
            print("🔥🔥🔥 NaN Loss Detected! 🔥🔥🔥")
            print("="*50)
            print("\n--- Problematic Batch Details ---")

            example_idx = 0
            predicted_token_ids = torch.argmax(shift_logits[example_idx], dim=-1)
            true_labels = shift_labels[example_idx]
            mask = true_labels != -100
            predicted_text = self.tokenizer.decode(predicted_token_ids[mask])
            true_text = self.tokenizer.decode(true_labels[mask])
                
            print(f"Input keys: {list(inputs.keys())}")
            print(f"\n--- SFT Debug (Step: {self.state.global_step}) ---")
            print(f"SFT Target Text:    '{true_text}'")
            print(f"SFT Target L:    '{true_labels}'")
            print(f"SFT Predicted Text: '{predicted_text}'")
            print(f"SFT Predicted L: '{predicted_token_ids}'")
            print("-------------------------------------------\n")
            raise TypeError("NAN NAN NAN NAN")

        return sft_loss

    def evaluate(self, 
            eval_dataset=None, 
            eval_dataloader=None,
            ignore_keys: Optional[List[str]] = None,
            metric_key_prefix: str = "eval",
            **kwargs):
        self.model.eval()
        is_deepspeed = hasattr(self.model, 'deepspeed') and self.model.deepspeed is not None
        local_rank = self.args.local_rank if hasattr(self.args, 'local_rank') else 0
        
        eval_dataloader = self.eval_dataloader
        if local_rank <= 0:
            iterator = tqdm(enumerate(eval_dataloader), total=len(eval_dataloader), desc="Evaluating")
        else:
            iterator = enumerate(eval_dataloader)

        score_list = []
        for step, batch in iterator:
            with torch.no_grad():
                with torch.autocast(
                    device_type="cuda",
                    enabled=(self.args.bf16 or self.args.bf16),
                    dtype=torch.float16 if self.args.bf16 else torch.bfloat16 if self.args.bf16 else torch.float32
                ):

                    batch = {k: (v.to(self.args.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                    if ignore_keys is not None:
                        batch = {k: v for k, v in batch.items() if k not in ignore_keys}
                    
                    logits = self.model(
                        input_ids=batch["input_ids"], 
                        attention_mask=batch["attention_mask"], 
                        use_cache=False
                    )["logits"]
                    logits = get_score(logits, self.yes_token_id, self.no_token_id)
                    score_list.append(logits.detach())

        scores = torch.concat(score_list, dim=0).reshape(-1)

        if is_deepspeed:
            ds_engine = self.model.deepspeed
            world_size = ds_engine.world_size
            gathered_scores = [torch.zeros_like(scores) for _ in range(world_size)]
            
            ds_engine.all_gather(gathered_scores, scores.contiguous())
            
            predictions = []
            for i in range(scores.size(0)):
                for j in range(len(gathered_scores)):
                    predictions.append(gathered_scores[j][i].item())
        elif local_rank != -1:
            import torch.distributed as dist
            if dist.is_initialized():
                world_size = dist.get_world_size()
                gathered_scores = [torch.zeros_like(scores) for _ in range(world_size)]
                dist.all_gather(gathered_scores, scores)
                predictions = []
                for i in range(scores.size(0)):
                    for j in range(len(gathered_scores)):
                        predictions.append(gathered_scores[j][i].item())
            else:
                predictions = scores.cpu().numpy().tolist()
        else:
            predictions = scores.cpu().numpy().tolist()

        if local_rank <= 0:
            self.calc_google_coverage(self.eval_dataset, predictions)
        
        if is_deepspeed:
            ds_engine.barrier()
        elif local_rank != -1 and 'dist' in locals() and dist.is_initialized():
            dist.barrier()
            
        return {f"{metric_key_prefix}_score": 0.0}

    def calc_google_coverage(self, eval_dataset, predictions):
        pass
    def get_eval_dataloader(self, dataset):
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=False)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=12,
            num_workers=self.args.dataloader_num_workers,
            sampler=sampler,
            shuffle=False,
            prefetch_factor=2,
            collate_fn=self.eval_collator)
        return dataloader