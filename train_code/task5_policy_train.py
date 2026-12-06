import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os 
import re
import torch
import json
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from util.config import require_env
from peft import LoraConfig, get_peft_model, TaskType
from reward_fun.reward_task5_policy import *


def build_dataset():

    with open('inference_process_data/task5/policy/train_prompt.json', 'r', encoding='utf-8') as file:
        train_prompt_all = json.load(file)

    with open(f'inference_process_data/task5/policy/pre_data_train_data.json', 'r', encoding='utf-8') as file:
        pre_data = json.load(file)

    prompts = []
    patient_ids = []
    pre_data_all = []

    for key, value in train_prompt_all.items():
        messages = [
            {"role": "system", "content": "你是一个医学诊断策略生成Agent。"},
            {"role": "user", "content": value}
        ]

        prompts.append(messages)
        patient_ids.append(key)
        pre_data_all.append(pre_data[key])

    return Dataset.from_dict({
        "prompt": prompts,
        "patient_key": patient_ids,
        "pre_data": pre_data_all
    })


model_name = require_env("SDA_TRAIN_MODEL")

output_dir = require_env("SDA_OUTPUT_DIR")


training_args = GRPOConfig(
    output_dir=output_dir,

    learning_rate=5e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_ratio = 0.1,
    lr_scheduler_type='cosine',
    logging_steps=10,
    bf16=True,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_generations=4,
    max_prompt_length=4096,
    max_completion_length=1024,
    num_train_epochs=1,
    save_steps=100,
    max_grad_norm=0.1,
    log_on_each_node=False,
    use_vllm=False,
    vllm_gpu_memory_utilization=.1,
    deepspeed=os.getenv("SDA_DEEPSPEED_CONFIG") or None,
    report_to="none"
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
)

lora_rank = 32
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]

lora_config = LoraConfig(
    r=lora_rank,
    lora_alpha=64,
    target_modules=target_modules,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token

dataset = build_dataset()

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[reward_fn],
    args=training_args,
    train_dataset=dataset,
)
 
trainer.train()
 
trainer.save_model(output_dir)
