"""Byte-level BPE tokenizer implemented from scratch.

This is the reference implementation: readable, fully tested, and used to check
the behaviour of the fast trainer (Hugging Face `tokenizers`) that the pipeline
uses on the full corpus. Both follow the same recipe:

1. Pre-tokenize text with a GPT-2-style regex, so merges never cross word,
   number or punctuation boundaries.
2. Represent every pre-token as UTF-8 bytes (ids 0..255), so any string is
   encodable and decoding is lossless.
3. Repeatedly merge the most frequent adjacent pair into a new token id.
   Ties are broken by the smallest pair, which makes training deterministic.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import regex

# GPT-2 pre-tokenization pattern, extended with Unicode letter / number classes.
PRETOKEN_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
_PRETOKEN_RE = regex.compile(PRETOKEN_PATTERN)


def pretokenize(text: str) -> list[str]:
    return _PRETOKEN_RE.findall(text)


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPE:
    def __init__(self, merges: list[tuple[int, int]] | None = None, special_tokens: list[str] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for rank, (a, b) in enumerate(self.merges):
            self.vocab[256 + rank] = self.vocab[a] + self.vocab[b]
        self.special_tokens = list(special_tokens or [])
        self.special_ids = {tok: len(self.vocab) + i for i, tok in enumerate(self.special_tokens)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, texts, vocab_size: int, special_tokens: list[str] | None = None) -> "ByteBPE":
        special_tokens = list(special_tokens or [])
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 256 + number of special tokens")

        # Count each distinct pre-token once, weighted by frequency.
        word_freq: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for piece in pretokenize(text):
                word_freq[tuple(piece.encode("utf-8"))] += 1
        words = {w: list(w) for w in word_freq}

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for w, ids in words.items():
                freq = word_freq[w]
                for a, b in zip(ids, ids[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best_count = max(pair_counts.values())
            best = min(p for p, c in pair_counts.items() if c == best_count)
            new_id = 256 + step
            merges.append(best)
            for w, ids in words.items():
                if len(ids) > 1:
                    words[w] = _merge(ids, best, new_id)
        return cls(merges, special_tokens)

    # --------------------------------------------------------------- encode
    def _encode_piece(self, piece: bytes) -> list[int]:
        ids = list(piece)
        while len(ids) > 1:
            pairs = [(self.ranks.get(p, float("inf")), p) for p in zip(ids, ids[1:])]
            rank, pair = min(pairs)
            if rank == float("inf"):
                break
            ids = _merge(ids, pair, 256 + int(rank))
        return ids

    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return self._encode_text(text)
        pattern = "(" + "|".join(regex.escape(t) for t in self.special_tokens) + ")"
        out: list[int] = []
        for part in regex.split(pattern, text):
            if part in self.special_ids:
                out.append(self.special_ids[part])
            elif part:
                out.extend(self._encode_text(part))
        return out

    def _encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            out.extend(self._encode_piece(piece.encode("utf-8")))
        return out

    def decode(self, ids: list[int]) -> str:
        inverse_special = {v: k for k, v in self.special_ids.items()}
        chunks: list[bytes] = []
        for i in ids:
            if i in inverse_special:
                chunks.append(inverse_special[i].encode("utf-8"))
            else:
                chunks.append(self.vocab[i])
        return b"".join(chunks).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ save/load
    def save(self, path: str | Path) -> None:
        data = {"merges": self.merges, "special_tokens": self.special_tokens}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in data["merges"]], data["special_tokens"])
