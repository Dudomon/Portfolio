import pytest
import torch

from ptgpt.configs import PRESETS, estimate_params, get_config
from ptgpt.model import GPT, GPTConfig, apply_rope, rope_cache


def tiny_config(**overrides) -> GPTConfig:
    base = dict(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32)
    base.update(overrides)
    return GPTConfig(**base)


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    x = torch.randint(0, 64, (3, 16))
    y = torch.randint(0, 64, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, 64)
    # Untrained model should be close to uniform: loss ~ ln(vocab).
    assert abs(loss.item() - torch.log(torch.tensor(64.0)).item()) < 0.5


def test_causality_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    x = torch.randint(0, 64, (1, 20))
    x_changed = x.clone()
    x_changed[0, 12:] = torch.randint(0, 64, (8,))
    logits_a, _ = model(x, x)
    logits_b, _ = model(x_changed, x_changed)
    assert torch.allclose(logits_a[0, :12], logits_b[0, :12], atol=1e-5)
    assert not torch.allclose(logits_a[0, 12:], logits_b[0, 12:], atol=1e-5)


def test_rope_preserves_norm_and_encodes_relative_position():
    cos, sin = rope_cache(16, 8, 10000.0)
    q = torch.randn(1, 1, 16, 8)
    rotated = apply_rope(q, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # Same vectors at positions (3, 5) and (10, 12): dot product depends only on the offset.
    a, b = torch.randn(8), torch.randn(8)
    seq_q = torch.zeros(1, 1, 16, 8)
    seq_k = torch.zeros(1, 1, 16, 8)
    seq_q[..., 3, :], seq_k[..., 5, :] = a, b
    seq_q[..., 10, :], seq_k[..., 12, :] = a, b
    rq, rk = apply_rope(seq_q, cos, sin), apply_rope(seq_k, cos, sin)
    d1 = (rq[0, 0, 3] * rk[0, 0, 5]).sum()
    d2 = (rq[0, 0, 10] * rk[0, 0, 12]).sum()
    assert torch.allclose(d1, d2, atol=1e-5)


def test_weight_tying():
    model = GPT(tiny_config())
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_param_formula_matches_model(name):
    cfg = get_config(name, vocab_size=1000, block_size=64)
    if estimate_params(cfg)["total"] > 50_000_000:
        pytest.skip("large preset: formula checked on smaller ones, skip allocating it")
    model = GPT(cfg)
    est = estimate_params(cfg)
    assert model.num_params() == est["total"]
    assert model.num_params(non_embedding=True) == est["non_embedding"]


def test_preset_names_match_non_embedding_size():
    for name, expected in [("3m", 3e6), ("10m", 10e6), ("25m", 25e6), ("125m", 85e6)]:
        n = estimate_params(get_config(name, vocab_size=32768))["non_embedding"]
        assert 0.6 * expected < n < 1.6 * expected, (name, n)


def test_rejects_sequence_longer_than_block():
    model = GPT(tiny_config(block_size=8))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 9, dtype=torch.long))


def test_generate_greedy_is_deterministic_and_stops_at_eot():
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    prompt = torch.tensor([[1, 2, 3]])
    a = model.generate(prompt, 10, temperature=0)
    b = model.generate(prompt, 10, temperature=0)
    assert torch.equal(a, b) and a.shape == (1, 13)
    first_new = int(a[0, 3])
    stopped = model.generate(prompt, 10, temperature=0, eot_id=first_new)
    assert stopped.shape == (1, 4)


def test_weight_decay_groups():
    model = GPT(tiny_config())
    decay, no_decay = model.optimizer_groups(0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert any(p is model.tok_emb.weight for p in no_decay["params"])
