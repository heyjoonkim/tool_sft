import argparse
import inspect
import json
import os
from typing import Any, Dict

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen3.5-4B-Instruct")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--eval_file")
    parser.add_argument("--output_dir", default="outputs/qwen4b-tool-lora-r8")
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_train_epochs", type=float, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--deepspeed")
    parser.add_argument("--report_to", default="none", help="Comma-separated list, for example wandb or none.")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--disable_gradient_checkpointing", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    return parser


def filter_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(cls.__init__)
    return {key: value for key, value in kwargs.items() if key in sig.parameters and value is not None}


def make_sft_config(args: argparse.Namespace) -> SFTConfig:
    report_to = [] if args.report_to == "none" else [item.strip() for item in args.report_to.split(",") if item.strip()]
    kwargs = {
        "output_dir": args.output_dir,
        "max_length": args.max_length,
        "packing": False,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "num_train_epochs": args.num_train_epochs,
        "max_grad_norm": 1.0,
        "weight_decay": args.weight_decay,
        "bf16": True,
        "gradient_checkpointing": not args.disable_gradient_checkpointing,
        "completion_only_loss": True,
        "assistant_only_loss": False,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps if args.eval_file else None,
        "eval_strategy": "steps" if args.eval_file else "no",
        "evaluation_strategy": "steps" if args.eval_file else "no",
        "save_total_limit": args.save_total_limit,
        "ddp_find_unused_parameters": False,
        "report_to": report_to,
        "deepspeed": args.deepspeed,
        "remove_unused_columns": False,
    }
    return SFTConfig(**filter_kwargs(SFTConfig, kwargs))


def print_trainable_parameters(model) -> None:
    trainable = 0
    total = 0
    for _, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
    ratio = 100 * trainable / total if total else 0
    print(f"trainable_params: {trainable:,} | total_params: {total:,} | trainable%: {ratio:.4f}")


def main() -> None:
    args = build_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    except Exception as exc:
        if args.attn_implementation == "flash_attention_2":
            print(f"FlashAttention2 load failed, retrying with default attention. Original error: {exc}")
            model_kwargs.pop("attn_implementation", None)
            model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
        else:
            raise

    if not args.disable_gradient_checkpointing:
        model.config.use_cache = False

    data_files = {"train": args.train_file}
    if args.eval_file:
        data_files["eval"] = args.eval_file
    dataset = load_dataset("json", data_files=data_files)

    required = {"prompt", "completion"}
    missing = required - set(dataset["train"].column_names)
    if missing:
        raise ValueError(f"train dataset is missing required columns: {sorted(missing)}")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    training_args = make_sft_config(args)
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset.get("eval"),
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "peft_config": peft_config,
    }
    trainer = SFTTrainer(**filter_kwargs(SFTTrainer, trainer_kwargs))

    print_trainable_parameters(trainer.model)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

