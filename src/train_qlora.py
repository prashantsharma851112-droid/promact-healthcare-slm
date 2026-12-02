"""
Multi-task QLoRA Supervised Fine-Tuning for Qwen/Qwen2.5-1.5B-Instruct.

Trains ONLY on assistant response tokens (system & user prompt tokens masked with -100),
logs training and validation loss curves to CSV and PNG, and saves LoRA adapters.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


class ChatSFTDataset(Dataset):
    """Tokenizes chat messages and masks non-assistant tokens with -100."""

    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 512):
        self.samples: List[Dict[str, List[int]]] = []
        raw_rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in raw_rows:
            messages = row["messages"]
            prompt_msgs = messages[:-1]
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )

            full_ids = tokenizer(
                full_text, truncation=True, max_length=max_length, add_special_tokens=False
            )["input_ids"]
            prompt_ids = tokenizer(
                prompt_text, truncation=True, max_length=max_length, add_special_tokens=False
            )["input_ids"]

            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            if len(labels) == len(full_ids) and any(x != -100 for x in labels):
                self.samples.append(
                    {
                        "input_ids": full_ids,
                        "attention_mask": [1] * len(full_ids),
                        "labels": labels,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.samples[idx]


class CausalLMDataCollator:
    """Right-pads input_ids, attention_mask, and labels (with -100)."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def save_loss_artifacts(log_history: List[Dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "loss_history.csv"
    train_pts, eval_pts = [], []
    for entry in log_history:
        step = entry.get("step")
        if "loss" in entry and step is not None:
            train_pts.append((step, entry["loss"]))
        if "eval_loss" in entry and step is not None:
            eval_pts.append((step, entry["eval_loss"]))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "step", "loss"])
        for s, l in train_pts:
            writer.writerow(["train", s, l])
        for s, l in eval_pts:
            writer.writerow(["val", s, l])

    if train_pts or eval_pts:
        plt.figure(figsize=(7, 4))
        if train_pts:
            plt.plot([p[0] for p in train_pts], [p[1] for p in train_pts], label="Train Loss")
        if eval_pts:
            plt.plot(
                [p[0] for p in eval_pts],
                [p[1] for p in eval_pts],
                marker="o",
                label="Validation Loss",
            )
        plt.xlabel("Optimizer Step")
        plt.ylabel("Cross-Entropy Loss")
        plt.title("QLoRA Training & Validation Loss Curve")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "loss_curve.png", dpi=160)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="QLoRA SFT for Healthcare SLM.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train_sft.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val_sft.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen2.5-1.5b-clinical-qlora"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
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
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = ChatSFTDataset(args.train_file, tokenizer, max_length=args.max_length)
    val_ds = ChatSFTDataset(args.val_file, tokenizer, max_length=args.max_length)
    print(f"Loaded {len(train_ds)} train samples and {len(val_ds)} validation samples.")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=CausalLMDataCollator(tokenizer.pad_token_id),
    )

    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_loss_artifacts(trainer.state.log_history, args.results_dir)
    print(f"Saved adapter to {args.output_dir} and loss curve to {args.results_dir}")


if __name__ == "__main__":
    main()
