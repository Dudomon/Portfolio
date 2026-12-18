"""Random-window batches from a memory-mapped token file.

Batches are a pure function of (seed, step, micro_step, rank): resuming from a
checkpoint replays exactly the batches an uninterrupted run would have seen, and
each data-parallel rank draws different windows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenDataset:
    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        self.tokens = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def batch(self, batch_size: int, block_size: int, seed: int, step: int,
              micro_step: int = 0, rank: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self) - block_size - 1
        if max_start <= 0:
            raise ValueError("split is shorter than one training window")
        rng = np.random.default_rng([seed, step, micro_step, rank])
        starts = rng.integers(0, max_start, size=batch_size)
        window = np.stack([self.tokens[s : s + block_size + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(window[:, :-1])
        y = torch.from_numpy(window[:, 1:])
        return x, y

    def eval_batches(self, n_batches: int, batch_size: int, block_size: int, seed: int = 1234):
        """Fixed evaluation windows, identical across runs for comparable val loss."""
        for i in range(n_batches):
            yield self.batch(batch_size, block_size, seed=seed, step=i)
