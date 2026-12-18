"""Compare tokenizer efficiency on held-out Portuguese text.

Metrics on the VALIDATION split (never used to train our tokenizer):
- tokens per word ("fertility"): lower means fewer tokens for the same text,
  so a longer effective context and cheaper training and inference;
- characters per token;
- share of words split into 3 or more tokens.

Reference tokenizers are downloaded from the Hugging Face Hub as plain
`tokenizer.json` files: GPT-2 (English-centric, 50k vocab) and Qwen2.5
(multilingual, 151k vocab).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

REFERENCE_TOKENIZERS = {
    "gpt2": "https://huggingface.co/openai-community/gpt2/resolve/main/tokenizer.json",
    "qwen2.5": "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json",
}


def fetch_reference(name: str, cache_dir: Path) -> Tokenizer:
    path = cache_dir / f"{name}.tokenizer.json"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(REFERENCE_TOKENIZERS[name], path)
    return Tokenizer.from_file(str(path))


def load_texts(val_jsonl: Path, max_docs: int) -> list[str]:
    texts = []
    with open(val_jsonl, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                break
            texts.append(json.loads(line)["text"])
    return texts


def measure(tok: Tokenizer, texts: list[str]) -> dict:
    n_tokens = n_words = n_chars = long_words = 0
    for text in texts:
        n_tokens += len(tok.encode(text).ids)
        n_chars += len(text)
        words = text.split()
        n_words += len(words)
        for word in words:
            if len(tok.encode(" " + word).ids) >= 3:
                long_words += 1
    return {
        "vocab_size": tok.get_vocab_size(),
        "tokens_per_word": round(n_tokens / n_words, 3),
        "chars_per_token": round(n_chars / n_tokens, 3),
        "words_split_3plus_pct": round(100 * long_words / n_words, 2),
        "total_tokens": n_tokens,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    ap.add_argument("--val-jsonl", type=Path, default=Path("data/clean/val.jsonl"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/tokenizer/reference"))
    ap.add_argument("--max-docs", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("results/tokenizer_fertility.json"))
    args = ap.parse_args(argv)

    texts = load_texts(args.val_jsonl, args.max_docs)
    results = {"ours (pt-wiki BPE)": measure(Tokenizer.from_file(str(args.tokenizer)), texts)}
    for name in REFERENCE_TOKENIZERS:
        results[name] = measure(fetch_reference(name, args.cache_dir), texts)
    report = {"documents": len(texts), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
