import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def token_dir(tmp_path: Path) -> Path:
    """Tiny packed dataset with a learnable pattern (repeating sequences)."""
    rng = np.random.default_rng(0)
    vocab = 64
    pattern = rng.integers(1, vocab, size=37)
    train = np.tile(pattern, 400).astype(np.uint16)
    val = np.tile(pattern, 40).astype(np.uint16)
    train.tofile(tmp_path / "train.bin")
    val.tofile(tmp_path / "val.bin")
    meta = {"vocab_size": vocab, "eot_id": 0, "dtype": "uint16",
            "splits": {"train": {"tokens": int(train.size)}, "val": {"tokens": int(val.size)}}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path
