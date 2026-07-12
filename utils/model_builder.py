from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from peft import LoraConfig, get_peft_model
import torch

def build_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side, tokenizer.truncation_side = 'left', 'right'
    if "qwen" in model_name.lower():
        tokenizer.add_special_tokens({"pad_token": "<|endoftext|>"})
    return tokenizer

def get_lora_config(model_name, is_cls=False):
    lora_config = LoraConfig(
        base_model_name_or_path=model_name,
        task_type= "SEQ_CLS" if is_cls else "CAUSAL_LM",
        r=32,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["embed_tokens", "q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    return lora_config

def build_model(model_name, tokenizer, attn_impl="flash_attention_2", dtype=torch.bfloat16, is_ds=False, is_hf=True, gradient_checkpointing=True, is_cls=False, is_lora=True):
    if is_cls:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True, attn_implementation=attn_impl, num_labels=1,
            **({"device_map": 'auto'} if torch.cuda.is_available() and not is_ds and is_hf else {"device_map": None})
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True, attn_implementation=attn_impl,
            **({"device_map": 'auto'} if torch.cuda.is_available() and not is_ds and is_hf else {"device_map": None})
        )
    model.config.pad_token_id = tokenizer.pad_token_id
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    model.enable_input_require_grads() 
    
    if is_lora:
        lora_config=get_lora_config(model_name, is_cls)
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    return model
