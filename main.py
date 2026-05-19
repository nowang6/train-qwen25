#!/usr/bin/env python3
"""
Full-parameter SFT of Qwen2.5-0.5B using DeepSeek V4 chat template.
Dataset: Chinese-DeepSeek-R1-Distill-data-110k
"""

import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from encoding_dsv4 import (
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
    bos_token,
    encode_messages,
    eos_token,
    thinking_end_token,
    thinking_start_token,
)

# ── Constants ───────────────────────────────────────────────────────────────

SYSTEM_MESSAGE = "You are a helpful assistant."
QUALITY_THRESHOLD = 5
MAX_SEQ_LENGTH = 2048

MODEL_PATH = "Qwen2.5-0.5B/"
DATA_PATH = "Chinese-DeepSeek-R1-Distill-data-110k/distill_r1_110k.jsonl"
OUTPUT_DIR = "qwen2.5-0.5b-dsv4-sft"

DSV4_SPECIAL_TOKENS = [
    bos_token,
    eos_token,
    thinking_start_token,
    thinking_end_token,
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
]


# ── Data formatting ──────────────────────────────────────────────────────────

def format_to_dsv4(example: dict) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": example["input"]},
    ]
    prompt = encode_messages(messages, thinking_mode="thinking", drop_thinking=True)
    return prompt + example["reasoning_content"] + thinking_end_token + example["content"] + eos_token


# ── Tokenization with loss masking ──────────────────────────────────────────

def tokenize_and_mask(tokenizer: AutoTokenizer, max_length: int):
    think_id = tokenizer.convert_tokens_to_ids(thinking_start_token)

    def _tokenize(example: dict) -> dict:
        text = format_to_dsv4(example)
        encoded = tokenizer(text, truncation=True, max_length=max_length, padding=False)
        labels = encoded["input_ids"].copy()

        try:
            think_pos = labels.index(think_id)
        except ValueError:
            think_pos = 0

        for i in range(think_pos):
            labels[i] = -100

        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"], "labels": labels}

    return _tokenize


# ── Main ────────────────────────────────────────────────────────────────────

def train(args):
    # 1. Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    num_added = tokenizer.add_tokens(DSV4_SPECIAL_TOKENS, special_tokens=True)
    print(f"Added {num_added} special tokens, vocab size: {len(tokenizer)}")

    # 2. Dataset
    print("Loading dataset...")
    dataset = load_dataset("json", data_files=args.data_path, split="train")
    dataset = dataset.filter(
        lambda x: x["score"] >= args.quality_threshold, num_proc=args.num_proc, desc="Filtering"
    )
    if args.max_samples > 0 and len(dataset) > args.max_samples:
        dataset = dataset.select(range(args.max_samples))
    print(f"After filters: {len(dataset)} samples (score >= {args.quality_threshold})")

    print("Tokenizing...")
    tokenized_dataset = dataset.map(
        tokenize_and_mask(tokenizer, args.max_length),
        remove_columns=dataset.column_names,
        num_proc=args.num_proc,
        desc="Tokenizing",
    )
    tokenized_dataset = tokenized_dataset.filter(
        lambda x: len(x["input_ids"]) > 0, num_proc=args.num_proc, desc="Filtering empty"
    )
    split_dataset = tokenized_dataset.train_test_split(test_size=0.01, seed=args.seed)

    # 3. Model
    print(f"Loading model from {args.model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.resize_token_embeddings(len(tokenizer))
    if model.config.tie_word_embeddings:
        model.tie_weights()
    model.config.use_cache = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,} ({trainable / 1e6:.2f}M)")

    # 4. Training config
    training_args = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field=None,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps if args.warmup_steps > 0 else 100,
        num_train_epochs=args.num_epochs if args.num_epochs > 0 else 2,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=args.seed,
        dataloader_num_workers=4,
        report_to="none",
        loss_type=args.loss_type,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"],
        processing_class=tokenizer,
    )

    trainer.train()

    final_dir = args.output_dir + "-final"
    print(f"Saving to {final_dir}...")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("Done.")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SFT Qwen2.5-0.5B with DeepSeek V4 template")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--quality-threshold", type=int, default=QUALITY_THRESHOLD)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-proc", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--max-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--num-epochs", type=int, default=-1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-type", default="nll", choices=["nll", "chunked_nll", "dft"])
    parser.add_argument("--warmup-steps", type=int, default=0)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
