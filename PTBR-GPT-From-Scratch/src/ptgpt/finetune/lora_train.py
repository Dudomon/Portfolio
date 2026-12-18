"""LoRA fine-tuning of a small instruct model for load-tender extraction (Hugging Face Transformers + PEFT).

Loss is computed on the answer tokens only: the system prompt and the email are
masked with -100, so the model learns to produce the JSON, not to repeat input.

    python -m ptgpt.finetune.lora_train --out-dir runs/lora
"""

from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import torch

# Use only local code and files: no kernels downloaded from the Hub at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from ptgpt.finetune.evaluate import DEFAULT_MODEL
from ptgpt.finetune.extract import build_messages, target_text

IGNORE = -100


def encode_example(tok, example: dict, max_len: int) -> dict:
    prompt = tok.apply_chat_template(build_messages(example["email"]), tokenize=False, add_generation_prompt=True)
    answer = target_text(example["target"]) + tok.eos_token
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tok(answer, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([IGNORE] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": input_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def load_split(path: Path, tok, max_len: int) -> list[dict]:
    return [encode_example(tok, json.loads(line), max_len) for line in path.read_text(encoding="utf-8").splitlines()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data-dir", type=Path, default=Path("data/extraction"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/lora"))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    train_ds = load_split(args.data_dir / "train.jsonl", tok, args.max_len)
    val_ds = load_split(args.data_dir / "val.jsonl", tok, args.max_len)
    steps = int(args.epochs * len(train_ds) / (args.batch_size * args.grad_accum))
    targs = TrainingArguments(
        output_dir=str(args.out_dir / "trainer"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, lr_scheduler_type="cosine", warmup_steps=max(1, steps // 20),
        weight_decay=0.0, bf16=torch.cuda.is_available(), logging_steps=10, eval_strategy="steps",
        eval_steps=50, save_strategy="no", report_to=[], seed=args.seed, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(tok.pad_token_id))
    trainer.train()
    model.save_pretrained(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))
    history = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    (args.out_dir / "train_log.json").write_text(json.dumps({
        "trainable_params": trainable, "total_params": total, "args": vars(args) | {"data_dir": str(args.data_dir),
                                                                                   "out_dir": str(args.out_dir)},
        "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
