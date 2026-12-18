#!/usr/bin/env bash
# Data-parallel benchmark on a rented Linux machine with 2 NVIDIA GPUs.
#
# Runs the same 125m-parameter training for a fixed number of steps with
# 1 GPU (no wrapping), 2 GPUs with DDP and 2 GPUs with FSDP2, then prints
# throughput and peak memory for each. Expects data/tokens/ to be present
# (copy it from the machine that ran the data pipeline, ~1.1 GB).
#
#   bash scripts/cloud_2gpu.sh
set -euo pipefail

STEPS=${STEPS:-300}
PRESET=${PRESET:-125m}
COMMON="--preset $PRESET --max-steps $STEPS --batch-size 16 --grad-accum 4 --eval-interval 100000 \
        --eval-batches 10 --ckpt-interval 100000 --log-interval 20"

pip install -e . >/dev/null

python -m ptgpt.train $COMMON --out-dir runs/cloud_1gpu
torchrun --standalone --nproc-per-node 2 -m ptgpt.train $COMMON --strategy ddp --out-dir runs/cloud_ddp
torchrun --standalone --nproc-per-node 2 -m ptgpt.train $COMMON --strategy fsdp --out-dir runs/cloud_fsdp

python - <<'EOF'
import json
from pathlib import Path
for run in ("cloud_1gpu", "cloud_ddp", "cloud_fsdp"):
    rows = [json.loads(l) for l in Path(f"runs/{run}/metrics.jsonl").read_text().splitlines()]
    speeds = [r["tok_per_s"] for r in rows if "tok_per_s" in r][2:]  # skip warm-up logs
    summary = json.loads(Path(f"runs/{run}/summary.json").read_text())
    print(f"{run:12s} world={summary['world_size']} tok/s={sum(speeds) / len(speeds):,.0f} "
          f"peak GB/rank={summary['peak_memory_gb_per_rank']:.2f} final train loss={rows[-1]['train_loss']}")
EOF
