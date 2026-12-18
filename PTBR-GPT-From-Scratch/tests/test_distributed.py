"""Multi-process tests: 2 CPU ranks over the gloo backend."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

SRC = str(Path(__file__).resolve().parents[1] / "src")

pytestmark = pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),
                                reason="torch.distributed with gloo is required")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torchrun(token_dir, out_dir, strategy, nproc=2, **extra):
    """Start `nproc` ranks with the env:// variables torchrun would set.

    The ranks are spawned directly because the torchrun agent on Windows always
    requests a libuv TCPStore, which Windows builds of PyTorch do not include.
    """
    args = {"preset": "1m", "data-dir": token_dir, "out-dir": out_dir, "block-size": 16, "batch-size": 4,
            "grad-accum": 2, "max-steps": 12, "lr": 3e-3, "warmup-tokens": 256, "eval-interval": 6,
            "eval-batches": 2, "ckpt-interval": 1000, "log-interval": 3, "device": "cpu", "dtype": "fp32",
            "strategy": strategy, **extra}
    cmd = [sys.executable, "-m", "ptgpt.train"]
    for key, value in args.items():
        cmd += [f"--{key}", str(value)]
    port = str(_free_port())
    procs = []
    for rank in range(nproc):
        env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
               "RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(nproc),
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "USE_LIBUV": "0", "OMP_NUM_THREADS": "1"}
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    try:
        outputs = [p.communicate(timeout=300)[0] for p in procs]
    finally:
        for p in procs:  # a failed rank leaves its peers blocked in a collective
            if p.poll() is None:
                p.kill()
    for p, out in zip(procs, outputs):
        assert p.returncode == 0, out[-4000:]
    return torch.load(Path(out_dir) / "ckpt.pt", weights_only=False)


def assert_same_weights(a, b, atol=1e-5):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.allclose(a[key], b[key], atol=atol), key


def test_fsdp_matches_ddp(token_dir, tmp_path):
    """Sharding must not change the math: FSDP and DDP see the same data and reach the same weights."""
    ddp = torchrun(token_dir, tmp_path / "ddp", "ddp")
    fsdp = torchrun(token_dir, tmp_path / "fsdp", "fsdp")
    assert ddp["step"] == fsdp["step"] == 12
    assert_same_weights(ddp["model"], fsdp["model"])


def test_fsdp_resume_matches_uninterrupted(token_dir, tmp_path):
    full = torchrun(token_dir, tmp_path / "full", "fsdp")
    torchrun(token_dir, tmp_path / "split", "fsdp", **{"stop-after-steps": 5})
    split = torchrun(token_dir, tmp_path / "split", "fsdp")
    assert split["step"] == 12
    assert_same_weights(full["model"], split["model"])


def test_fsdp_checkpoint_loads_in_single_process_model(token_dir, tmp_path):
    from ptgpt.model import GPT, GPTConfig

    ckpt = torchrun(token_dir, tmp_path / "fsdp", "fsdp")
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])  # full, unsharded state dict
    x = torch.randint(0, 64, (1, 8))
    _, loss = model(x, x)
    assert torch.isfinite(loss)
