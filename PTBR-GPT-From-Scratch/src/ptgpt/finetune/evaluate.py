"""Evaluate a base model (prompt only) or a LoRA adapter on the extraction test set.

    python -m ptgpt.finetune.evaluate --name prompt_only
    python -m ptgpt.finetune.evaluate --name few_shot --shots 3
    python -m ptgpt.finetune.evaluate --name lora --adapter runs/lora
"""

from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import torch

# Use only local code and files: no kernels downloaded from the Hub at run time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM, AutoTokenizer

from ptgpt.finetune.extract import aggregate, build_messages, field_matches, parse_json

DEFAULT_MODEL = "data/models/qwen2.5-0.5b-instruct"


def load(model_path: str, adapter: str | None, device: str):
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"  # batched generation continues from the right edge
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    return tok, model.eval()


@torch.no_grad()
def generate_batch(tok, model, emails: list[str], device: str, shots: list[dict] | None = None,
                   max_new_tokens: int = 256) -> list[str]:
    prompts = [tok.apply_chat_template(build_messages(e, shots), tokenize=False, add_generation_prompt=True)
               for e in emails]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def pick_shots(train_path: Path, n: int) -> list[dict]:
    """First n training examples with distinct templates (deterministic)."""
    shots, seen = [], set()
    for line in train_path.read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        if ex["template"] not in seen:
            shots.append(ex)
            seen.add(ex["template"])
        if len(shots) == n:
            break
    return shots


def run(model_path: str, adapter: str | None, data: Path, batch_size: int, limit: int | None, device: str,
        shots: list[dict] | None = None) -> tuple[dict, list]:
    examples = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines()][:limit]
    tok, model = load(model_path, adapter, device)
    results, valid, rows = [], [], []
    start = time.time()
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        for ex, text in zip(chunk, generate_batch(tok, model, [e["email"] for e in chunk], device, shots)):
            pred = parse_json(text)
            matches = field_matches(pred, ex["target"])
            results.append(matches)
            valid.append(pred is not None)
            rows.append({"template": ex["template"], "output": text, "matches": matches})
    metrics = aggregate(results, valid)
    metrics["seconds"] = round(time.time() - start, 1)
    return metrics, rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", type=Path, default=Path("data/extraction/test.jsonl"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shots", type=int, default=0, help="solved training examples added to the prompt")
    ap.add_argument("--out-dir", type=Path, default=Path("results/extraction"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    shots = pick_shots(args.data.parent / "train.jsonl", args.shots) if args.shots else None
    metrics, rows = run(args.model, args.adapter, args.data, args.batch_size, args.limit, args.device, shots)
    metrics["shots"] = args.shots
    metrics["adapter"] = args.adapter
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(args.out_dir / f"{args.name}_outputs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
