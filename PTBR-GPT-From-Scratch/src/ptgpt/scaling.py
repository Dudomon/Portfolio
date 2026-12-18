"""Small-scale scaling study: train a ladder of model sizes, fit a power law.

Each model gets a token budget proportional to its non-embedding size
(default 20 tokens per parameter, the compute-optimal ratio reported by
Hoffmann et al., 2022). Final validation loss is then fitted as

    L(N) = a * N^(-alpha) + c

where c is the irreducible loss for this data and tokenizer.

    python -m ptgpt.scaling run --presets 1m 3m 6m 10m 25m
    python -m ptgpt.scaling analyze
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ptgpt.configs import estimate_params, get_config
from ptgpt.train import TrainArgs, train


def run_ladder(presets: list[str], tokens_per_param: float, runs_dir: Path, data_dir: str,
               vocab_size: int, batch_size: int, grad_accum: int, lr_by_preset: dict[str, float]) -> None:
    for name in presets:
        n = estimate_params(get_config(name, vocab_size))["non_embedding"]
        out_dir = runs_dir / f"scaling_{name}"
        if (out_dir / "summary.json").exists():
            print(f"{name}: already done, skipping")
            continue
        args = TrainArgs(
            preset=name, data_dir=data_dir, out_dir=str(out_dir), batch_size=batch_size,
            grad_accum=grad_accum, max_tokens=tokens_per_param * n,
            lr=lr_by_preset.get(name, 1e-3), warmup_tokens=min(20e6, 0.05 * tokens_per_param * n),
            eval_interval=200, eval_batches=50, ckpt_interval=500,
        )
        print(f"=== {name}: {n:,} non-embedding params, {args.max_tokens / 1e6:.0f}M tokens")
        train(args)


def fit_power_law(n: np.ndarray, loss: np.ndarray) -> dict:
    """Grid-search the irreducible loss c, least squares for log(L - c) = log a - alpha log N."""
    best = None
    for c in np.linspace(0.0, loss.min() * 0.98, 400):
        y = np.log(loss - c)
        x = np.log(n)
        slope, intercept = np.polyfit(x, y, 1)
        resid = float(np.sum((y - (slope * x + intercept)) ** 2))
        if best is None or resid < best["residual"]:
            best = {"a": float(math.exp(intercept)), "alpha": float(-slope), "c": float(c), "residual": resid}
    return best


def analyze(runs_dir: Path, out_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for summary_path in sorted(runs_dir.glob("scaling_*/summary.json")):
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = [json.loads(l) for l in (summary_path.parent / "metrics.jsonl").read_text().splitlines()]
        runs.append({
            "preset": s["args"]["preset"],
            "non_embedding_params": s["params_non_embedding"],
            "total_params": s["params_total"],
            "tokens": s["total_steps"] * s["tokens_per_step"],
            "final_val_loss": s["final_val_loss"],
            "curve": [(m["tokens"], m["val_loss"]) for m in metrics if "val_loss" in m],
        })
    if len(runs) < 3:
        raise SystemExit("need at least 3 finished runs to fit a scaling law")
    runs.sort(key=lambda r: r["non_embedding_params"])
    n = np.array([r["non_embedding_params"] for r in runs], dtype=float)
    loss = np.array([r["final_val_loss"] for r in runs], dtype=float)
    fit = fit_power_law(n, loss)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(n, loss, color="#2f5d8a", zorder=3, label="trained models")
    for r in runs:
        ax.annotate(r["preset"], (r["non_embedding_params"], r["final_val_loss"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    grid = np.logspace(np.log10(n.min() / 1.5), np.log10(n.max() * 8), 100)
    ax.plot(grid, fit["a"] * grid ** (-fit["alpha"]) + fit["c"], color="#c0504d",
            label=f"fit: {fit['a']:.1f}·N^-{fit['alpha']:.3f} + {fit['c']:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("non-embedding parameters (N)")
    ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("Validation loss vs model size (20 tokens / parameter)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "scaling_loss_vs_params.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for r in runs:
        tokens, losses = zip(*r["curve"])
        ax.plot(np.array(tokens) / 1e6, losses, label=r["preset"])
    ax.set_xscale("log")
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss during training")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "scaling_loss_curves.png", dpi=150)
    plt.close(fig)

    report = {"fit": fit, "runs": [{k: v for k, v in r.items() if k != "curve"} for r in runs]}
    (out_dir / "scaling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--presets", nargs="+", default=["1m", "3m", "6m", "10m", "25m"])
    run.add_argument("--tokens-per-param", type=float, default=20.0)
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument("--data-dir", default="data/tokens")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--grad-accum", type=int, default=8)
    an = sub.add_parser("analyze")
    an.add_argument("--runs-dir", type=Path, default=Path("runs"))
    an.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args(argv)

    if args.cmd == "run":
        meta = json.loads((Path(args.data_dir) / "meta.json").read_text(encoding="utf-8"))
        # Smaller models tolerate larger learning rates.
        lrs = {"1m": 3e-3, "3m": 2e-3, "6m": 1.5e-3, "10m": 1.2e-3, "25m": 1e-3, "50m": 8e-4}
        run_ladder(args.presets, args.tokens_per_param, args.runs_dir, args.data_dir,
                   meta["vocab_size"], args.batch_size, args.grad_accum, lrs)
    else:
        print(json.dumps(analyze(args.runs_dir, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
