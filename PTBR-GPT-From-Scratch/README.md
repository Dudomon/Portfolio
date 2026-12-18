# PT-BR GPT From Scratch

A GPT-style decoder-only Transformer trained from scratch on Portuguese Wikipedia, plus a
LoRA fine-tuning study with Hugging Face Transformers. Everything from the tokenizer to the
training loop is written here in PyTorch: data cleaning and deduplication, a byte-level BPE
tokenizer, the model (RoPE, RMSNorm, SwiGLU, weight tying), the training loop with
checkpoint resume, data-parallel training with DDP and FSDP2, and a small scaling-law study.

> **Portfolio project, small scale.** The largest model trained here has about 42M
> parameters (26M non-embedding) and saw about 0.5B tokens on a single RTX 4070 Ti (12 GB).
> It shows the full pre-training workflow and the engineering around it; it does not show
> training at billion-parameter scale, and the generated text is fluent-looking Portuguese,
> not a useful assistant. See [What is and is not verified](#what-is-and-is-not-verified).

## Results at a glance

| What | Result |
|---|---|
| Corpus | 871k Portuguese Wikipedia articles after cleaning, 537.5M training tokens |
| Tokenizer | 1.46 tokens per word vs 2.26 for GPT-2: **36% fewer tokens** for the same text |
| Largest model trained | 42.5M params (25.7M non-embedding), 514M tokens, validation loss **3.16** nats/token |
| Scaling study | 5 sizes at 20 tokens/parameter, fit `L(N) = 88.0 · N^-0.239 + 1.65` |
| Distributed | DDP and FSDP2 in the same script; FSDP matches DDP weights and resumes exactly (2-rank tests) |
| Fine-tuning (Qwen2.5-0.5B + LoRA) | exact JSON records on unseen email formats: 0% prompt-only, 20% few-shot, **88.3% LoRA** |

![Validation loss vs model size](results/scaling_loss_vs_params.png)

## Pipeline

```mermaid
flowchart LR
    A[Wikipedia pt dump<br/>6 parquet shards, 1.6 GB] --> B[prepare<br/>clean, filter, dedup,<br/>split by article]
    B --> C[train BPE tokenizer<br/>32k vocab, train split only]
    C --> D[pack<br/>uint16 token files<br/>+ end-of-text]
    D --> E[train GPT<br/>single GPU / DDP / FSDP2]
    E --> F[scaling study<br/>5 sizes, power-law fit]
    E --> G[sample]
```

| Step | Module | Output |
|---|---|---|
| Clean and split | `ptgpt.data.prepare` | `data/clean/{train,val}.jsonl`, `prepare_stats.json` |
| Tokenizer | `ptgpt.tokenizer.train_tokenizer` | `data/tokenizer/tokenizer.json` |
| Tokenizer comparison | `ptgpt.tokenizer.fertility` | `results/tokenizer_fertility.json` |
| Packing | `ptgpt.data.pack` | `data/tokens/{train,val}.bin` |
| Training | `ptgpt.train` | `runs/<name>/{ckpt.pt,metrics.jsonl,summary.json}` |
| Scaling study | `ptgpt.scaling` | `results/scaling*.png`, `results/scaling.json` |
| Sampling | `ptgpt.sample` | text |
| Fine-tuning study | `ptgpt.finetune.*` | `results/extraction/*.json` |

## Data

Source: the `20231101.pt` snapshot of [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)
on the Hugging Face Hub (CC BY-SA 3.0 / GFDL). The cleaning rules live in
`src/ptgpt/data/clean.py`, each as a small tested function:

- Unicode NFC normalization, unified whitespace, at most one blank line between paragraphs.
- Trailing reference sections cut (`Referências`, `Ligações externas`, `Ver também`, ...).
- Trailing category names and empty headings removed: short lines without sentence-final
  punctuation at the end of an article. This rule was added after reading samples of the
  first pass, where category lists such as "Municípios da Espanha por nome" survived.
- Disambiguation pages and articles under 200 characters dropped.
- Exact deduplication on a case- and whitespace-insensitive hash.
- Train/validation split by a hash of the article title, so an article is never split
  across the two sides. 0.5% of articles go to validation.

| | Articles | Characters | Tokens |
|---|---:|---:|---:|
| Input | 1,112,246 | | |
| Dropped: too short (after cleaning) | 228,729 | | |
| Dropped: disambiguation | 7,598 | | |
| Dropped: exact duplicate | 102 | | |
| **Train** | **871,438** | **2.26B** | **537.5M** |
| **Validation** | **4,379** | **11.8M** | **2.8M** |

Cleaning takes about 5 minutes, packing about 7 minutes on a desktop CPU.

## Tokenizer

A byte-level BPE tokenizer with a 32,768-token vocabulary (fits in `uint16`), GPT-2-style
pre-tokenization and one `<|endoftext|>` special token, trained on 600M characters of the
training split.

There are two implementations. `ptgpt/tokenizer/bpe.py` is a from-scratch reference
(pre-tokenization, byte alphabet, merge loop with deterministic tie-breaking, encode/decode,
special tokens, save/load) with unit tests. The production tokenizer is trained with the
Rust `tokenizers` library using the same recipe, because the pure-Python merge loop is far
too slow for hundreds of millions of characters.

Fertility on 2,000 held-out validation articles (lower tokens per word is better):

| Tokenizer | Vocabulary | Tokens per word | Characters per token | Words split into 3+ tokens | Tokens for the sample |
|---|---:|---:|---:|---:|---:|
| **This project (pt-wiki BPE)** | 32,768 | **1.46** | **4.24** | **9.3%** | **1.52M** |
| Qwen2.5 | 151,665 | 1.87 | 3.31 | 22.6% | 1.96M |
| GPT-2 | 50,257 | 2.26 | 2.73 | 33.5% | 2.37M |

The project tokenizer needs **36% fewer tokens than GPT-2** and 22% fewer than Qwen2.5 for
the same Portuguese text, with a vocabulary less than a quarter of Qwen2.5's.

GPT-2's tokenizer was built for English, so Portuguese words with accents and common
suffixes (`-ção`, `-mente`, `-ões`) break into many pieces. A smaller, language-specific
vocabulary encodes the same text in fewer tokens, which means a longer effective context
and cheaper training for the same text.

## Model

`src/ptgpt/model.py`, about 200 lines:

- token embeddings tied with the output projection;
- pre-norm residual blocks with RMSNorm;
- causal multi-head self-attention with rotary position embeddings (RoPE), computed with
  `F.scaled_dot_product_attention` so PyTorch can use fused attention kernels;
- SwiGLU feed-forward network with hidden size 8/3 of the model width;
- no bias terms; residual projections initialized with std `0.02 / sqrt(2 * n_layer)`.

Size presets (`src/ptgpt/configs.py`), with parameter counts for the 32k vocabulary:

| Preset | Layers | Heads | Width | Non-embedding params | Total params |
|---|---:|---:|---:|---:|---:|
| 1m | 4 | 4 | 128 | 0.85M | 5.0M |
| 3m | 4 | 4 | 256 | 3.2M | 11.6M |
| 6m | 6 | 6 | 288 | 6.0M | 15.4M |
| 10m | 6 | 6 | 384 | 10.6M | 23.2M |
| 25m | 8 | 8 | 512 | 25.7M | 42.5M |
| 50m | 10 | 10 | 640 | 49.6M | 70.5M |
| 125m | 12 | 12 | 768 | 85.0M | 110.1M |
| 350m | 24 | 16 | 1024 | 303.6M | 337.2M |
| 1b | 24 | 16 | 2048 | 1,214M | 1,281M |

Presets up to 25m were trained. The larger ones are there to show that the same code scales
by configuration; training them in useful time needs multi-GPU hardware. The closed-form
parameter formula is checked against the real module in the tests.

## Training

`src/ptgpt/train.py`:

- AdamW (fused on CUDA), weight decay on matrices only, betas (0.9, 0.95);
- linear warmup then cosine decay to 10% of the peak learning rate;
- gradient accumulation and gradient clipping at 1.0;
- bf16 autocast on CUDA, TF32 matmuls;
- random training windows drawn from a memory-mapped token file; each batch is a pure
  function of `(seed, step, micro_step, rank)`;
- validation loss on fixed windows, identical across runs, so runs are comparable;
- atomic checkpoints (write to a temp file, then rename) and exact resume: a run stopped at
  step 8 and resumed ends with the same weights as an uninterrupted run (tested);
- `torch.compile` behind a flag.

One practical finding: with a 32k vocabulary, a micro-batch of 32 sequences of 512 tokens
needs about 12 GB, which spills from GPU memory into shared system memory on Windows and
cuts throughput by more than 4x (about 20k vs 90k tokens/s for the 25m preset). The default
is therefore 16 sequences per micro-batch with 8 accumulation steps (65,536 tokens per
optimizer step).

### Data-parallel training (DDP and FSDP2)

The same script runs data-parallel when launched with several ranks:

- `--strategy ddp`: `DistributedDataParallel`, gradients all-reduced once per optimizer
  step (`no_sync` on the other micro-batches).
- `--strategy fsdp`: PyTorch FSDP2 (`fully_shard`), one shard group per Transformer block
  plus the root (tied embeddings and final norm). Parameters, gradients and optimizer state
  are sharded across ranks; gradient sync is skipped on non-final micro-batches with
  `set_requires_gradient_sync`.
- Every rank draws different windows; logged loss is averaged across ranks.
- Checkpoints are saved as full, unsharded state dicts through
  `torch.distributed.checkpoint.state_dict`, so a run trained with FSDP on two ranks can be
  resumed or sampled on a single device.

Tests in `tests/test_distributed.py` start two CPU processes over the gloo backend and check
that FSDP reaches the same weights as DDP on the same data, that an FSDP run stopped and
resumed matches an uninterrupted one, and that an FSDP checkpoint loads into a plain
single-process model. `scripts/cloud_2gpu.sh` runs a 1-GPU vs DDP vs FSDP throughput
comparison for a rented 2-GPU Linux machine.

## Scaling study

`python -m ptgpt.scaling run` trains five sizes, each with a token budget of 20 tokens per
non-embedding parameter (the compute-optimal ratio reported by Hoffmann et al., 2022), then
`analyze` fits `L(N) = a · N^-alpha + c` (grid search on `c`, least squares in log space).

| Preset | Non-embedding params | Training tokens | Optimizer steps | Final validation loss |
|---|---:|---:|---:|---:|
| 1m | 0.85M | 17M | 1,042 | 5.027 |
| 3m | 3.2M | 64M | 981 | 4.143 |
| 6m | 6.0M | 120M | 1,824 | 3.758 |
| 10m | 10.6M | 212M | 3,242 | 3.479 |
| 25m | 25.7M | 514M | 7,843 | 3.160 |

Fit: `a = 88.0`, `alpha = 0.239`, `c = 1.65` (irreducible loss for this data and tokenizer),
residual 4e-4 in log space.

![Validation loss during training](results/scaling_loss_curves.png)

Notes, including what went wrong:

- **The first 1m run was a bad point.** With the default 65,536 tokens per step, the 1m
  model got only 260 optimizer steps and ended at 6.33, far above the trend. It was retrained
  with 16,384 tokens per step (1,042 steps) and reached 5.03. All other sizes use 65,536
  tokens per step. The first run is kept as `runs/ablation_1m_batch64k`. Lesson: at very
  small token budgets, the number of optimizer steps, not just tokens, limits the result.
- Learning rates were set by hand per size (3e-3 for 1m down to 1e-3 for 25m), not tuned
  by a sweep. A sweep would move individual points.
- Five points over 1.5 orders of magnitude constrain `alpha` and `c` only loosely. The fit
  predicts about 2.77 for the 125m preset (85M non-embedding params, 1.7B tokens); that is a
  prediction to test on bigger hardware, not a result.
- Total GPU time for the five runs: about 2.5 hours on one RTX 4070 Ti. The 25m preset
  trains at about 90k tokens/s with bf16 autocast.

## Samples from the 25m model

Temperature 0.8, top-k 50, seed 0 (`results/samples_25m.txt`). Prompt in bold:

> **O Brasil é** uma nação sem um governo democraticamente eleito, com suas eleições
> legislativas normais. A Constituição Federal de 1988 instituiu um Conselho de Ministros, ...

> **A cidade de Curitiba** é uma das sedes de diversos órgãos culturais, ...
>
> História
>
> A história da cidade de Curitiba remonta ao ano de 1566, quando o bandeirante ...

> **O futebol chegou ao Brasil** em 1954, com o clube na Copa do Brasil: o Grêmio. No ano
> seguinte já havia ainda o Grêmio campeão do Campeonato Gaúcho. ...

The model has learned Portuguese grammar, agreement, accents and the structure of Wikipedia
articles (section headings, dates, "remonta ao ano de"). The facts are wrong: Brazil has
elected governments, and the dates and clubs are invented. That is the expected behaviour of
a 42M-parameter model trained on half a billion tokens, and the reason the second part of
the project fine-tunes an existing pretrained model instead of this one.

## Fine-tuning study: LoRA on Qwen2.5-0.5B-Instruct

The second part uses Hugging Face Transformers and PEFT on a task closer to production work:
turning freight load-tender emails into a fixed JSON record (reference, shipper, origin and
destination city/state, pickup and delivery dates, equipment, weight, commodity, rate,
hazmat, temperature: 14 fields).

**Data** (`ptgpt.finetune.synth_emails`): synthetic emails generated from random load records,
with varied surface forms for dates (`12/18`, `Dec 18`, `Thursday 12/18`, `December 18th`),
weights (`42k lbs`, `42,000#`), rates (`$2,350 all-in`, `rate TBD` -> null), equipment
aliases (`drop deck` -> step deck) and noise (forwarded headers, signatures). Company names
are random word combinations. Train (2,000) and validation (200) use 8 email templates; the
**test set (300) uses 3 templates that never appear in training** (a narrative paragraph, a
reversed-order message and a CSV row), so it measures generalization to new wording.

**Training** (`ptgpt.finetune.lora_train`): LoRA rank 16, alpha 32, on all attention and MLP
projections (8.8M trainable parameters, 1.75% of the model), 2 epochs, lr 2e-4 cosine,
bf16, loss on the answer tokens only (prompt masked with -100). 25 minutes on the RTX 4070 Ti.

**Results** on the 300 held-out-template test emails, greedy decoding, same system prompt:

| Method | Valid JSON | Field accuracy | Exact record (all 14 fields) |
|---|---:|---:|---:|
| Prompt only (schema in system prompt) | 100% | 69.3% | 0.0% |
| Few-shot (3 solved training examples in the prompt) | 100% | 85.2% | 20.0% |
| **LoRA fine-tuned** | **100%** | **99.1%** | **88.3%** |

Per-field accuracy is in `results/extraction/*.json`. The prompt-only model kept returning
`"Houston, TX"` as the city although the prompt asks for the city name only, and mapped
equipment aliases inconsistently; few-shot fixed most of the formatting, not the
normalization rules.

**Where the LoRA model still fails.** 35 of 300 records are wrong; 29 of them come from the
CSV template, and all 26 `weight_lbs` errors are in that template. The generator writes weights such as `33,199 lbs`
inside an unquoted CSV row, so the thousands separator is also a column separator and the
model reads `33`. That is a flaw in the synthetic data, not only in the model: the input is
genuinely ambiguous. It was found after evaluating on the test set and was deliberately left
unfixed, because changing the generator after seeing test results would tune the benchmark to
the model.

**Caveat.** Synthetic, template-generated data is much easier than real email: the training
loss fell to near zero within the first epoch. These numbers show the method (masked-loss
LoRA, held-out templates, prompt and few-shot baselines), not the accuracy one would get on
real freight email.

## Running locally

Requires Python 3.11+ and a CUDA build of PyTorch (CPU works for the tests).

```bash
pip install -e ".[dev,finetune]"

# 1. data (downloads 1.6 GB of parquet shards into data/raw first)
python -m ptgpt.data.prepare
python -m ptgpt.tokenizer.train_tokenizer
python -m ptgpt.tokenizer.fertility
python -m ptgpt.data.pack

# 2. training
python -m ptgpt.train --preset 25m --max-tokens 514e6 --out-dir runs/25m
python -m ptgpt.sample --ckpt runs/25m/ckpt.pt --prompt "O Brasil é"

# 3. scaling study
python -m ptgpt.scaling run
python -m ptgpt.scaling analyze

# 4. data-parallel (Linux, 2 GPUs)
torchrun --standalone --nproc-per-node 2 -m ptgpt.train --strategy fsdp --preset 125m --max-steps 300

# 5. fine-tuning study
python -m ptgpt.finetune.synth_emails
python -m ptgpt.finetune.evaluate --name prompt_only
python -m ptgpt.finetune.evaluate --name few_shot --shots 3
python -m ptgpt.finetune.lora_train --out-dir runs/lora
python -m ptgpt.finetune.evaluate --name lora --adapter runs/lora

pytest
```

Download of the raw shards:

```bash
mkdir -p data/raw && cd data/raw
for i in 0 1 2 3 4 5; do
  curl -LO "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.pt/train-0000$i-of-00006.parquet"
done
```

## Tests and CI

`pytest` runs on CPU in about a minute: cleaning rules, the reference BPE (round-trip on any
Unicode, determinism, special tokens), model properties (causality, RoPE relative-position
property, weight tying, parameter formula), the learning-rate schedule, deterministic
batches, a short training run that must learn a repeating pattern, exact resume, the
two-process DDP/FSDP tests, the power-law fit, and the extraction scoring.
GitHub Actions runs the suite on every push with CPU PyTorch.

## What is and is not verified

Verified here, with the numbers above produced by the code in this repository:

- data pipeline, tokenizer and fertility comparison on the full Portuguese Wikipedia snapshot;
- training of five model sizes up to 42.5M parameters on one RTX 4070 Ti, and the power-law fit;
- DDP and FSDP2 correctness on 2 CPU processes (gloo): same weights as each other, exact
  resume, checkpoint portable to a single process;
- LoRA fine-tuning and the three-way comparison on the synthetic extraction test set.

Not verified yet:

- **multi-GPU throughput.** DDP and FSDP2 were run on CPU ranks only. `scripts/cloud_2gpu.sh`
  is written for a 2-GPU Linux machine but has not been run, so there are no GPU scaling
  numbers here;
- **DeepSpeed and Megatron-LM** are not used in this project;
- training at billion-parameter scale, tensor or pipeline parallelism, and long multi-node runs;
- `torch.compile` speed-ups (Triton is not available on this Windows machine);
- any downstream benchmark for the pretrained model beyond validation loss and samples;
- extraction accuracy on real emails.

## License

MIT for the code. Wikipedia text is CC BY-SA 3.0 / GFDL; Qwen2.5-0.5B-Instruct is Apache 2.0.
Data, tokenizers, checkpoints and adapters are not committed.
