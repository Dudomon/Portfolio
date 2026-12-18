import json

import pytest
import torch

from ptgpt import configs
from ptgpt.data.loader import TokenDataset
from ptgpt.train import TrainArgs, lr_at, train


@pytest.fixture(autouse=True)
def tiny_preset(monkeypatch):
    monkeypatch.setitem(configs.PRESETS, "test", dict(n_layer=2, n_head=2, n_embd=32))


def make_args(token_dir, out_dir, **overrides) -> TrainArgs:
    base = dict(preset="test", data_dir=str(token_dir), out_dir=str(out_dir), block_size=16,
                batch_size=8, grad_accum=2, max_steps=60, lr=3e-3, warmup_tokens=256,
                eval_interval=30, eval_batches=4, ckpt_interval=1000, log_interval=10,
                device="cpu", dtype="fp32")
    base.update(overrides)
    return TrainArgs(**base)


def test_lr_schedule_warmup_peak_and_floor():
    lrs = [lr_at(s, 100, 10, 1.0, 0.1) for s in range(110)]
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[9] == pytest.approx(1.0)
    assert all(a >= b - 1e-12 for a, b in zip(lrs[10:100], lrs[11:100]))  # monotone decay
    assert lrs[99] == pytest.approx(0.1, abs=1e-3)
    assert lrs[105] == pytest.approx(0.1)


def test_batches_are_deterministic_and_rank_dependent(token_dir):
    data = TokenDataset(token_dir, "train")
    x1, y1 = data.batch(4, 16, seed=1, step=5)
    x2, _ = data.batch(4, 16, seed=1, step=5)
    x3, _ = data.batch(4, 16, seed=1, step=5, rank=1)
    assert torch.equal(x1, x2) and not torch.equal(x1, x3)
    assert torch.equal(x1[:, 1:], y1[:, :-1])  # targets are inputs shifted by one


def test_training_learns_the_pattern(token_dir, tmp_path):
    summary = train(make_args(token_dir, tmp_path / "run"))
    records = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    first, last = records[0]["train_loss"], records[-1]["train_loss"]
    assert last < first * 0.5
    assert summary["final_val_loss"] < 1.5  # the repeating pattern is learnable
    assert (tmp_path / "run" / "summary.json").exists()


def test_resume_reproduces_uninterrupted_run(token_dir, tmp_path):
    torch.use_deterministic_algorithms(True)
    try:
        train(make_args(token_dir, tmp_path / "full", max_steps=20))
        train(make_args(token_dir, tmp_path / "split", max_steps=20, stop_after_steps=8))
        assert not (tmp_path / "split" / "summary.json").exists()
        train(make_args(token_dir, tmp_path / "split", max_steps=20))
    finally:
        torch.use_deterministic_algorithms(False)
    full = torch.load(tmp_path / "full" / "ckpt.pt", weights_only=False)
    split = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)
    assert full["step"] == split["step"] == 20
    for k in full["model"]:
        assert torch.allclose(full["model"][k], split["model"][k], atol=1e-6), k
