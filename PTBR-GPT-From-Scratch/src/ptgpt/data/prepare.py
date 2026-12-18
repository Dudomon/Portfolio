"""Read raw Wikipedia parquet shards, clean, deduplicate and split into train / val.

Output (one JSON object per line: {"title": ..., "text": ...}):
    <out>/train.jsonl
    <out>/val.jsonl
    <out>/prepare_stats.json   counts per rule, characters kept, split sizes
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from ptgpt.data.clean import clean_article, content_hash, split_bucket


def iter_articles(raw_dir: Path):
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files found in {raw_dir}")
    for path in files:
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(batch_size=2048, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            yield from zip(titles, texts)


def prepare(raw_dir: Path, out_dir: Path, val_per_mille: int = 5, limit: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    chars = Counter()
    seen: set[str] = set()
    start = time.time()

    with open(out_dir / "train.jsonl", "w", encoding="utf-8") as f_train, \
         open(out_dir / "val.jsonl", "w", encoding="utf-8") as f_val:
        for n, (title, text) in enumerate(iter_articles(raw_dir)):
            if limit is not None and n >= limit:
                break
            counts["input"] += 1
            cleaned, reason = clean_article(title, text or "")
            if cleaned is None:
                counts[reason] += 1
                continue
            digest = content_hash(cleaned)
            if digest in seen:
                counts["duplicate"] += 1
                continue
            seen.add(digest)
            split = "val" if split_bucket(title) < val_per_mille else "train"
            line = json.dumps({"title": title, "text": cleaned}, ensure_ascii=False)
            (f_val if split == "val" else f_train).write(line + "\n")
            counts[f"kept_{split}"] += 1
            chars[split] += len(cleaned)

    stats = {
        "documents": dict(counts),
        "characters": dict(chars),
        "val_fraction_per_mille": val_per_mille,
        "seconds": round(time.time() - start, 1),
    }
    (out_dir / "prepare_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/clean"))
    ap.add_argument("--val-per-mille", type=int, default=5, help="validation share, in 1/1000 of articles")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N articles (debug)")
    args = ap.parse_args(argv)
    stats = prepare(args.raw_dir, args.out_dir, args.val_per_mille, args.limit)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
