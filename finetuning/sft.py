"""
Supervised Fine-Tuning (SFT) — HuggingFace models pe free GPU ke saath.
Uses QLoRA (4-bit quantization + LoRA) to run 7B models on free Kaggle GPU.

Supported base models (sab free):
  - microsoft/phi-3-mini-4k-instruct   (3.8B — best for free GPU)
  - mistralai/Mistral-7B-Instruct-v0.2 (7B — Kaggle P100 pe fit)
  - meta-llama/Meta-Llama-3.1-8B       (needs HF token)
  - Qwen/Qwen2.5-1.5B-Instruct         (1.5B — CPU pe bhi chalta hai)

Usage:
    python finetuning/sft.py --model microsoft/phi-3-mini-4k-instruct \
                              --data data/chat_data.jsonl \
                              --output outputs/phi3-finetuned
"""

import os
import json
import argparse
import torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer


CHAT_TEMPLATE = """<|system|>
{system}<|end|>
<|user|>
{user}<|end|>
<|assistant|>
{assistant}<|end|>"""


def load_jsonl_dataset(path: str) -> Dataset:
    """
    JSONL format:
    {"system": "...", "user": "...", "assistant": "..."}
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = CHAT_TEMPLATE.format(
                system=obj.get("system", "You are a helpful assistant."),
                user=obj["user"],
                assistant=obj["assistant"],
            )
            records.append({"text": text})
    ds = Dataset.from_list(records)
    print(f"Dataset loaded: {len(ds)} samples from {path}")
    return ds


def get_bnb_config() -> BitsAndBytesConfig:
    """4-bit QLoRA config — 7B model free GPU pe"""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def run_sft(args):
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    use_4bit = torch.cuda.is_available() and args.use_qlora

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        token=os.getenv("HF_TOKEN"),
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=get_bnb_config() if use_4bit else None,
        torch_dtype=torch.bfloat16 if not use_4bit else None,
        device_map=device_map,
        token=os.getenv("HF_TOKEN"),
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
    )
    model.config.use_cache = False  # Training ke time cache off

    # LoRA config
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Dataset
    dataset = load_jsonl_dataset(args.data)
    split = dataset.train_test_split(test_size=0.05, seed=42)

    # Training arguments
    Path(args.output).mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.05,
        learning_rate=args.lr,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=500,
        load_best_model_at_end=True,
        report_to="none",
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        lr_scheduler_type="cosine",
        group_by_length=True,  # Faster — similar length sequences ek saath
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        packing=True,  # Multiple short examples ek sequence me pack karo
    )

    print(f"\nFine-tuning {args.model}...")
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"\nModel saved → {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="microsoft/phi-3-mini-4k-instruct")
    parser.add_argument("--data", default="data/chat_data.jsonl")
    parser.add_argument("--output", default="outputs/finetuned")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--use-qlora", action="store_true", default=True)
    args = parser.parse_args()
    run_sft(args)
