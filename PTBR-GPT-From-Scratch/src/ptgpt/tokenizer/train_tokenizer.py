"""Train the production byte-level BPE tokenizer on the cleaned training split.

Uses the Rust `tokenizers` library for speed, configured with the same recipe as
the reference implementation in `bpe.py` (byte-level alphabet, GPT-2-style
pre-tokenization, one end-of-text special token). Only the TRAIN split is read,
so the validation text never influences the vocabulary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"


def iter_texts(train_jsonl: Path, max_chars: int):
    used = 0
    with open(train_jsonl, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            yield text
            used += len(text)
            if used >= max_chars:
                return


def build_tokenizer(texts, vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-jsonl", type=Path, default=Path("data/clean/train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--max-chars", type=int, default=600_000_000, help="training sample size in characters")
    args = ap.parse_args(argv)

    if args.vocab_size > 65535:
        raise SystemExit("vocab-size must fit in uint16 (<= 65535) for the packed token files")
    tok = build_tokenizer(iter_texts(args.train_jsonl, args.max_chars), args.vocab_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(args.out))
    meta = {"vocab_size": tok.get_vocab_size(), "eot_id": tok.token_to_id(EOT), "max_chars": args.max_chars}
    (args.out.parent / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
