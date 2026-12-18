"""Generate text from a trained checkpoint.

Example:
    python -m ptgpt.sample --ckpt runs/25m/ckpt.pt --prompt "O Brasil é"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ptgpt.model import GPT, GPTConfig
from ptgpt.tokenizer.train_tokenizer import EOT


def load_model(ckpt_path: Path, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    ap.add_argument("--prompt", action="append", required=True, help="repeat for several prompts")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    tok = Tokenizer.from_file(str(args.tokenizer))
    model = load_model(args.ckpt, args.device)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    for prompt in args.prompt:
        idx = torch.tensor([tok.encode(prompt).ids], device=args.device)
        out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k,
                             eot_id=tok.token_to_id(EOT), generator=gen)
        text = tok.decode(out[0].tolist(), skip_special_tokens=True)
        print("=" * 70)
        print(text)


if __name__ == "__main__":
    main()
