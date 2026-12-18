"""Train a GPT from scratch on packed token files, on one device or data-parallel.

Features: AdamW with decoupled weight decay, linear warmup + cosine decay,
gradient accumulation, gradient clipping, bf16 autocast on CUDA, periodic
evaluation on fixed validation windows, atomic checkpoints and exact resume.

Distributed training (launch with torchrun):
- ddp:  DistributedDataParallel, full model replica on every rank;
- fsdp: PyTorch FSDP2 (`fully_shard`), parameters, gradients and optimizer
        state sharded across ranks, one shard group per Transformer block.
Checkpoints are always saved as full (unsharded) state dicts, so a run can be
resumed or sampled with any strategy and any number of ranks.

Examples:
    python -m ptgpt.train --preset 25m --max-tokens 500e6 --out-dir runs/25m
    torchrun --nproc-per-node 2 -m ptgpt.train --strategy fsdp --preset 125m ...
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

from ptgpt.configs import get_config
from ptgpt.data.loader import TokenDataset
from ptgpt.model import GPT, GPTConfig


@dataclass
class TrainArgs:
    preset: str = "25m"
    data_dir: str = "data/tokens"
    out_dir: str = "runs/debug"
    block_size: int = 512
    batch_size: int = 16  # per rank; 32 x 512 overflows 12 GB VRAM with a 32k vocab
    grad_accum: int = 8
    max_tokens: float = 100e6
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_tokens: float = 10e6
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dropout: float = 0.0
    eval_interval: int = 250
    eval_batches: int = 40
    ckpt_interval: int = 1000
    log_interval: int = 10
    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"  # bf16 on CUDA, fp32 on CPU
    strategy: str = "auto"  # none | ddp | fsdp ; auto = ddp when launched with several ranks
    compile: bool = False
    max_steps: int | None = None  # overrides max_tokens when set (tests, smoke runs)
    stop_after_steps: int | None = None  # stop early but keep the full LR schedule (resume tests)


@dataclass
class DistInfo:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def lr_at(step: int, total_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))


def _setup_distributed(device_pref: str) -> tuple[DistInfo, str]:
    info = DistInfo(int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)),
                    int(os.environ.get("LOCAL_RANK", 0)))
    use_cuda = device_pref.startswith("cuda") or (device_pref == "auto" and torch.cuda.is_available())
    if use_cuda:
        device = f"cuda:{info.local_rank}" if info.enabled or device_pref in ("auto", "cuda") else device_pref
        torch.cuda.set_device(torch.device(device))
    else:
        device = "cpu"
    if info.enabled and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    return info, device


def _autocast(device: str, dtype: str):
    if dtype == "auto":
        dtype = "bf16" if device.startswith("cuda") else "fp32"
    if dtype == "fp32":
        return torch.autocast(device_type=device.split(":")[0], enabled=False)
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    return torch.autocast(device_type=device.split(":")[0], dtype=torch_dtype)


def _wrap(model: GPT, strategy: str, info: DistInfo, device: str) -> torch.nn.Module:
    """Return the module used for forward/backward. FSDP2 shards `model` in place."""
    if strategy == "none":
        return model
    if strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(model, device_ids=[info.local_rank] if device.startswith("cuda") else None)
    if strategy == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh(device.split(":")[0], (info.world_size,))
        for block in model.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)  # root: embeddings (tied with lm_head) and final norm
        return model
    raise ValueError(f"unknown strategy {strategy!r}")


def _no_grad_sync(run_model: torch.nn.Module, strategy: str, sync: bool):
    """Skip the gradient all-reduce / reduce-scatter on all but the last micro-batch."""
    if strategy == "ddp" and not sync:
        return run_model.no_sync()
    if strategy == "fsdp":
        run_model.set_requires_gradient_sync(sync)
    return contextlib.nullcontext()


def _scalar(t) -> float:
    return float(t.full_tensor().item() if hasattr(t, "full_tensor") else t.item())


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: TokenDataset, args: TrainArgs, device: str) -> float:
    """Mean loss on fixed validation windows (identical on every rank)."""
    model.eval()
    losses = []
    for x, y in data.eval_batches(args.eval_batches, args.batch_size, args.block_size):
        with _autocast(device, args.dtype):
            _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(args: TrainArgs) -> dict:
    info, device = _setup_distributed(args.device)
    strategy = args.strategy if args.strategy != "auto" else ("ddp" if info.enabled else "none")
    if strategy != "none" and not info.enabled:
        raise SystemExit(f"strategy {strategy!r} needs several ranks: launch with torchrun")
    torch.manual_seed(args.seed)  # same initial weights on every rank
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    if info.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    train_data = TokenDataset(args.data_dir, "train")
    val_data = TokenDataset(args.data_dir, "val")
    vocab_size = train_data.meta["vocab_size"]

    tokens_per_step = args.batch_size * args.block_size * args.grad_accum * info.world_size
    total_steps = args.max_steps or math.ceil(args.max_tokens / tokens_per_step)
    warmup_steps = max(1, min(total_steps // 10, math.ceil(args.warmup_tokens / tokens_per_step)))
    min_lr = args.lr * args.min_lr_ratio

    ckpt_path = out_dir / "ckpt.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.exists() else None
    cfg = GPTConfig(**ckpt["model_config"]) if ckpt else get_config(args.preset, vocab_size, args.block_size, args.dropout)

    model = GPT(cfg).to(device)
    n_total, n_non_emb = model.num_params(), model.num_params(non_embedding=True)
    run_model = _wrap(model, strategy, info, device)
    optimizer = torch.optim.AdamW(
        model.optimizer_groups(args.weight_decay), lr=args.lr, betas=(args.beta1, args.beta2),
        fused=device.startswith("cuda"),
    )
    sd_options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    step = 0
    if ckpt is not None:
        set_state_dict(model, optimizer, model_state_dict=ckpt["model"], optim_state_dict=ckpt["optimizer"],
                       options=StateDictOptions(full_state_dict=True))
        step = ckpt["step"]
        if info.is_main:
            print(f"resumed from {ckpt_path} at step {step}")
    if args.compile:
        run_model = torch.compile(run_model)

    meta = {
        "args": asdict(args),
        "model_config": cfg.to_dict(),
        "params_total": n_total,
        "params_non_embedding": n_non_emb,
        "strategy": strategy,
        "world_size": info.world_size,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
    }
    if info.is_main:
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"params: {n_total:,} total, {n_non_emb:,} non-embedding; strategy={strategy} "
              f"x{info.world_size}; {total_steps} steps x {tokens_per_step:,} tokens")
    log = open(out_dir / "metrics.jsonl", "a", encoding="utf-8") if info.is_main else None

    def save(step_done: int) -> None:
        model_sd, optim_sd = get_state_dict(model, optimizer, options=sd_options)  # collective
        if info.is_main:
            _atomic_save({"model": model_sd, "optimizer": optim_sd, "step": step_done,
                          "model_config": cfg.to_dict(), "args": asdict(args), "strategy": strategy}, ckpt_path)
        if info.enabled:
            dist.barrier()

    t0 = time.time()
    tokens_since = 0
    val_loss = None
    last_step = total_steps if args.stop_after_steps is None else min(total_steps, args.stop_after_steps)
    while step < last_step:
        lr = lr_at(step, total_steps, warmup_steps, args.lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            x, y = train_data.batch(args.batch_size, args.block_size, args.seed, step, micro, rank=info.rank)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with _no_grad_sync(run_model, strategy, sync=micro == args.grad_accum - 1):
                with _autocast(device, args.dtype):
                    _, loss = run_model(x, y)
                (loss / args.grad_accum).backward()
            loss_sum += loss.detach()
        grad_norm = _scalar(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_since += tokens_per_step

        record = None
        if step % args.log_interval == 0 or step == last_step:
            if info.enabled:
                dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)
            elapsed = time.time() - t0
            record = {"step": step, "tokens": step * tokens_per_step, "lr": lr,
                      "train_loss": round(loss_sum.item() / args.grad_accum, 4), "grad_norm": round(grad_norm, 4),
                      "tok_per_s": round(tokens_since / max(elapsed, 1e-9))}
            t0, tokens_since = time.time(), 0
        if step % args.eval_interval == 0 or step == total_steps:
            val_loss = evaluate(run_model, val_data, args, device)
            record = record or {"step": step, "tokens": step * tokens_per_step}
            record["val_loss"] = round(val_loss, 4)
        if record is not None and info.is_main:
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(record)
        if step % args.ckpt_interval == 0 or step == last_step:
            save(step)

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else None
    summary = {**meta, "final_step": step, "final_val_loss": val_loss, "peak_memory_gb_per_rank": peak_gb}
    if info.is_main:
        log.close()
        if step == total_steps:
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if info.enabled:
        dist.destroy_process_group()
    return summary


def parse_args(argv: list[str] | None = None) -> TrainArgs:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainArgs()
    for field, value in asdict(defaults).items():
        flag = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(flag, action="store_true", default=value)
        elif field in ("max_steps", "stop_after_steps"):
            ap.add_argument(flag, type=int, default=value)
        else:
            ap.add_argument(flag, type=type(value), default=value)
    return TrainArgs(**vars(ap.parse_args(argv)))


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
