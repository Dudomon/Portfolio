"""Model size presets.

Up to 50m, names give the approximate NON-embedding parameter count, the quantity
used in scaling-law fits. 125m, 350m and 1b follow the usual GPT-2 / Pythia naming
(approximate total size). The small presets are trained locally; the large ones exist to
show the same code scales up (they need multi-GPU hardware to train in useful time).
"""

from __future__ import annotations

from ptgpt.model import GPTConfig

PRESETS: dict[str, dict] = {
    #            layers  heads  width
    "1m":   dict(n_layer=4,  n_head=4,  n_embd=128),
    "3m":   dict(n_layer=4,  n_head=4,  n_embd=256),
    "6m":   dict(n_layer=6,  n_head=6,  n_embd=288),
    "10m":  dict(n_layer=6,  n_head=6,  n_embd=384),
    "25m":  dict(n_layer=8,  n_head=8,  n_embd=512),
    "50m":  dict(n_layer=10, n_head=10, n_embd=640),
    "125m": dict(n_layer=12, n_head=12, n_embd=768),
    "350m": dict(n_layer=24, n_head=16, n_embd=1024),
    "1b":   dict(n_layer=24, n_head=16, n_embd=2048),
}


def get_config(name: str, vocab_size: int, block_size: int = 512, dropout: float = 0.0) -> GPTConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return GPTConfig(vocab_size=vocab_size, block_size=block_size, dropout=dropout, **PRESETS[name])


def estimate_params(cfg: GPTConfig) -> dict:
    """Closed-form parameter count (matches GPT.num_params, verified in tests)."""
    d, h = cfg.n_embd, cfg.ffn_hidden
    per_layer = 4 * d * d + 3 * d * h + 2 * d  # qkv + proj, SwiGLU, two RMSNorm weights
    non_embedding = cfg.n_layer * per_layer + d  # + final norm
    embedding = cfg.vocab_size * d
    return {"non_embedding": non_embedding, "embedding": embedding, "total": non_embedding + embedding}
