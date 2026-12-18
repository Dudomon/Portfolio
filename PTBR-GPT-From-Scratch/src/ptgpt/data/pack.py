"""Tokenize the cleaned splits into flat uint16 token files.

Each document is encoded and followed by the end-of-text token, then all
documents are concatenated into one array per split:
    <out>/train.bin, <out>/val.bin  (numpy uint16, memory-mappable)
    <out>/meta.json                 vocab size, eot id, token counts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ptgpt.tokenizer.train_tokenizer import EOT


def iter_batches(jsonl: Path, batch_docs: int):
    batch: list[str] = []
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            batch.append(json.loads(line)["text"])
            if len(batch) == batch_docs:
                yield batch
                batch = []
    if batch:
        yield batch


def pack_split(tok: Tokenizer, jsonl: Path, out_bin: Path, eot_id: int, batch_docs: int = 2048) -> dict:
    n_tokens = n_docs = 0
    with open(out_bin, "wb") as f:
        for batch in iter_batches(jsonl, batch_docs):
            encodings = tok.encode_batch(batch)
            for enc in encodings:
                ids = np.asarray(enc.ids + [eot_id], dtype=np.uint16)
                ids.tofile(f)
                n_tokens += ids.size
            n_docs += len(batch)
    return {"documents": n_docs, "tokens": n_tokens}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    ap.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/tokens"))
    args = ap.parse_args(argv)

    tok = Tokenizer.from_file(str(args.tokenizer))
    if tok.get_vocab_size() > 65535:
        raise SystemExit("tokenizer vocabulary does not fit in uint16")
    eot_id = tok.token_to_id(EOT)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"vocab_size": tok.get_vocab_size(), "eot_id": eot_id, "dtype": "uint16", "splits": {}}
    for split in ("train", "val"):
        meta["splits"][split] = pack_split(tok, args.clean_dir / f"{split}.jsonl", args.out_dir / f"{split}.bin", eot_id)
        print(split, meta["splits"][split])
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
