[English](#english) | [Português](#português)

<a name="english"></a>

# Gold Trading RL Research

Recurrent multi-head PPO for intraday gold (XAUUSD, 5-minute bars), with a rule-based "teacher",
a custom simulation environment and a sealed out-of-sample evaluation protocol.

> **Research project.** This is not financial advice and not a trading product. Every number
> below comes from offline backtests on historical data. Nothing here claims live or forward
> trading performance, and the held-out results show that the long-side model did **not**
> generalise.

## The problem

Can a reinforcement-learning agent improve on a simple, rule-based intraday strategy for gold?
The rules propose entries at fixed 16-point stop / 42-point target brackets. The agent decides
which proposals to take and when to close, with up to two concurrent 0.01-lot positions.
The research question is whether the agent adds value after costs **on data it never saw**.
The short answer from this project: it did not on the long side, and only one checkpoint did on
the short side.

## Architecture

```mermaid
flowchart LR
    A[Broker M5 OHLCV export<br/>private, not included] --> B[run131_feature_engine<br/>M5 grid checks, gaps, M15 aggregation]
    B --> C[transformer<br/>features, heuristic labels,<br/>train-only normalisation stats]
    C --> D[(dataset bundle .npz<br/>+ metadata.json)]
    D --> E[RevivalEnv / Run132Env<br/>2 position slots, SL/TP, masks,<br/>cost, rule teacher]
    E -- observation --> N[EnhancedVecNormalize<br/>per-group stats, clipping]
    N --> P[PolicyV1<br/>recurrent core + entry and<br/>management heads + critic]
    P -- actions --> E
    E -- events --> R[reward_v1<br/>clipped equity delta]
    R --> T[RecurrentPPOTrainer<br/>PPO + decaying teacher supervision]
    E -- teacher targets --> T
    T --> P
    P --> V[eval.continuous_walk<br/>one continuous out-of-sample replay]
```

| Stage | Module (`src/gold_rl/`) | What it does |
|---|---|---|
| Data and features | `run131_feature_engine.py`, `transformer.py` | Validates the M5 grid and records gaps, aggregates complete M15 bars, then builds 8 per-bar micro features over a 72-bar window, 39 indicators (volatility, efficiency, trend, momentum, structure, participation), 10 time/session features, multi-timeframe context and heuristic semantic labels. Normalisation statistics are fitted on TRAIN rows only. |
| Environment | `revival.py`, `run131_env.py`, `run132_risk_observation.py`, `session_breakdown_setup.py` | Bar-by-bar simulator with two slots, a fixed bracket, max hold, action masks and a deterministic rule "teacher". `Run132Env` (the latest version) replaces one channel with ATR/stop and keeps the bundle arrays untouched. |
| Reward | `reward_v1.py` | Decomposed reward with a full breakdown. The current recipe uses a clipped mark-to-market equity delta (scale 0.003, clip 0.12) and sets most shaped terms to zero. |
| Policy | `policy_v1.py` | Multi-head recurrent actor-critic. The current core is a 2-layer residual CIFG-LSTM. The config calls it `xlstm`, but the code says it is not the xLSTM from the paper. It has operational entry and management heads plus a separate GRU critic. Invalid actions are removed by logit masking. |
| Normaliser | `enhanced_vecnormalize.py` | Per-feature-group statistics with robust clipping. It can be frozen for evaluation. |
| Training | `train_recurrent_ppo_v1.py` | Single-env recurrent PPO with adaptive LR and KL early stop. Supervised imitation of the teacher is added as auxiliary cross-entropy losses: the entry coefficient starts at 0.04 and decays to zero by 2M steps (a competence gate can re-add 0.001 if the policy stops acting), and the management coefficient decays from 0.004 to 0.0015 by 3M steps. |
| Evaluation | `eval.py` | Canonical continuous replay (`continuous_walk`) with a frozen normaliser and deterministic actions. It reconciles the ledger with the equity curve and marks open positions at the end. |

The full effective training configuration (482 fields) of the latest long-side run is in
[`configs/run136a_long_recipe.json`](configs/run136a_long_recipe.json). The dataset build
configuration is in [`configs/run132_m5_dataset_config.json`](configs/run132_m5_dataset_config.json).

**Supervised parts.** The current architecture has no separate supervised model in the decision
path. Supervision comes from the teacher-imitation losses inside the PPO trainer. A separately
trained "late give-back" classifier exists in the environment, but the current recipe runs it in
telemetry-only mode (`sft_late_giveback_operational=false`). Its weights and training script are
not included, and the environment reports `checkpoint_missing` and continues without it.

## Design decisions worth discussing

1. **The agent filters a rule teacher instead of trading freely.** Entries are hard-masked to bars
   where the deterministic teacher has an actionable signal. PPO learns to accept or skip those
   proposals and to manage exits. This cuts the action space enough for learning to be feasible
   with one environment, but it also caps what the agent can do. The final benchmark showed the
   teacher's entries are no better than random entries.
2. **Imitation first, then RL.** A cross-entropy loss towards the teacher makes the policy act at
   all early in training. It decays to zero by 2M steps so PPO is not tied to the teacher. A
   competence gate re-adds a small coefficient if the policy collapses into never acting.
3. **The reward evolved from shaped to plain.** The v0 spec ([`docs/SPEC_v0.md`](docs/SPEC_v0.md))
   had about ten shaped terms (close quality, churn, re-entry, hedge quality). The current recipe
   keeps the decomposed reward code but sets most of those terms to zero and rewards a clipped
   equity delta, so the training signal is the same quantity the evaluation measures (net PnL
   after costs).
4. **Explicit position state for the management heads.** Slot features (side, age, PnL, MFE/MAE,
   cooldown) go straight to the management heads instead of being inferred from recurrent memory.
5. **Causality by construction.** Higher-timeframe context uses only closed candles, and labels
   are generated only inside TRAIN. There are tests for causality under future perturbation and
   for "forming candle never leaks".
6. **Evaluation as a sealed protocol.** Checkpoint lists, windows, statistics and decision rules
   are fixed and hashed before any new price is read. A parity gate must reproduce the cached
   result bit for bit before new numbers are produced.

## Validation methodology

- **Instrument and data:** GOLD/XAUUSD M5 bars from a broker MT5 export, in the broker's raw
  clock. The long-side dataset spans Jun 2014 to Aug 2026. The short-side dataset starts Apr 2024.
- **Temporal splits, never random:** long side TRAIN 2014-06 to 2026-05-29, then development
  windows. The development weeks Jun 1 to Aug 28 2026 (13 weeks) were used to **select**
  checkpoints, so they are in-sample for selection.
- **Held-out test:** nine full weeks, Sep 7 to Nov 6 2026, built only from rows that did not exist
  in any dataset before the protocol was sealed. It was evaluated once, with no re-selection.
- **Population, not one checkpoint:** each side reports the distribution of all 81 checkpoints in
  the last 2M training steps, the pre-selected checkpoint, and a rank correlation between
  selection-window and held-out results (circular block bootstrap, 5,000 draws, blocks of 8
  checkpoints) to test whether checkpoint selection carried information.
- **Continuous replay:** one episode over the whole window with no weekly resets, a frozen
  normaliser, deterministic actions, and open positions marked to market minus an exit-cost
  reserve at the end.
- **Walk-forward style studies:** the regime-filter study picks its parameter each year using
  only earlier years (its code is not included here, only its result). The entry-offer benchmark
  uses year-by-year matched random controls with a family-wise max-T placebo; its code, protocol
  and tests are in [`experiments/long_offer_benchmark`](experiments/long_offer_benchmark).

**Costs and execution: modelled vs not modelled**

| Modelled | Not modelled |
|---|---|
| Fixed round-trip cost of 0.20 price points per trade (0.20 USD per 0.01 lot), deducted from realised PnL | Variable spread at fill. Spread observation channels are forced to zero (a RAW-account assumption). The v0 spec had costs disabled entirely; the current version charges the fixed 0.20 |
| Decision at bar close, fill at next bar open | Slippage beyond the fixed cost, latency, partial fills |
| Stop and target from bar high/low, stop first when both are hit in one bar | Gaps through a barrier: fills happen at the barrier price, which is optimistic |
| Max hold of 288 bars (24 h) enforced | Swap / overnight financing |
| Fixed 0.01 lot per slot, at most two slots | Position sizing, margin, account-level risk |

## Results

All figures are **net USD for 0.01-lot positions** (1 price point = 1 USD) from offline
replays. They include the fixed 0.20 cost and use the continuous replay described above.
**Sharpe ratio is not reported** because the project did not compute it. Drawdown (DD) is the
maximum peak-to-trough of the bar-marked equity curve. PF is profit factor on closed trades.

### Main result: sealed held-out test (9 weeks, 2026-09-07 to 2026-11-06)

**Long side, Run136 arm A** (81 checkpoints between 28M and 30M training steps):

| | Held-out, 9 weeks | Selection window, 13 weeks (in-sample for selection) |
|---|---:|---:|
| Mean net of the 81 checkpoints | **-216.37** | +32.19 |
| Median net | -226.89 | +41.70 |
| Checkpoints with positive net | **3.7%** (3 of 81) | 67.9% |
| Median DD | 263.40 | 200.30 |
| Median trades | 39 | 61 |
| Pre-selected checkpoint (best on the selection window) | **-216.58**, DD 233.68, PF 0.34, 28 trades, win rate 10.7% | +304.41, DD 90.75, 44 trades |
| Final 30M checkpoint | +45.55, DD 76.64, 15 trades | -38.52 |
| Rule teacher alone | -807.94, DD 935.75, 101 trades | - |

**Short side, Run133** (81 checkpoints between 18M and 20M steps):

| | Held-out, 9 weeks | Selection window, 13 weeks |
|---|---:|---:|
| Mean net of the 81 checkpoints | **-7.72** | +272.68 |
| Checkpoints with positive net | 45.7% | 88.9% |
| Median DD / median trades | 253.77 / 97 | 259.39 / 132 |
| Pre-selected checkpoint (13.6M steps, outside the 81-checkpoint window) | **+209.56**, DD 188.37, PF 1.24, 110 trades, win rate 50.0% | +791.35 |

**Reading.** The long agent's apparent edge disappeared out of sample: the checkpoint that was
best on the selection window became a typical, losing checkpoint. The selection-to-held-out rank
correlation was weakly positive on the long side (Spearman +0.34, 95% CI [+0.03, +0.52]). An
exploratory follow-up traced this to persistence of trade **frequency**, not of per-trade
quality: checkpoints that trade less lose less. On the short side, selection carried no
information (Spearman -0.10, CI [-0.34, +0.14]). The average checkpoint was roughly flat (45.7%
positive). The pre-selected checkpoint stayed positive and ranked near the top of the window
(96th percentile), but earned about 38% of the weekly rate it showed on the window it was chosen
on. That is one checkpoint, not evidence of a reliable edge. Gold fell about 8% over the held-out period, so a single nine-week window is one
market regime.

### What did not work

| Study | Question | Outcome |
|---|---|---|
| Entry-offer benchmark ([`experiments/long_offer_benchmark`](experiments/long_offer_benchmark)) | Do any of 74 predeclared causal long-entry rules (8 families) beat matched random buys year by year, 2014 to May 2026? | **No.** None passed the gates. The largest t-statistic (+2.40) equals the average maximum that chance produces (placebo mean +2.41, p95 +3.57). The teacher's own entries: +0.012 R excess over matched random buys, positive in 5 of 13 years. |
| Weight averaging of neighbouring checkpoints | Is checkpoint-to-checkpoint variance noise around a better centre? | **No.** The averaged policy beat the median of its members in 4 of 10 step windows (8 required). |
| Teacher vs PPO on the 13-week window | Does PPO destroy value the teacher had? | **No, the window was hostile.** Teacher -150.51 (DD 705.05, 181 trades, 23.8% win rate). Median of 801 PPO checkpoints from 10M to 30M steps: -35.26. Mean -40.93, with 38.5% positive. |
| Slow-regime exposure filter (gold trend over 4 to 52 weeks, chosen yearly from past data only) | Does vetoing long entries in weak trends improve the teacher? | **Do not advance.** It failed 4 of 6 predeclared gates, including a within-year placebo (p = 0.65). |

These results are not reproducible from this repository alone because they need the private
broker data and trained weights, which are not published. The code paths that produced them
(`eval.continuous_walk`, the environment and the trainer) are included and tested.

## How to run

Requires Python 3.11+ (developed on 3.14). No GPU and no network access are needed after
installing the packages.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Full offline test suite (synthetic data only)
python -m pytest -q

# Smoke run: synthetic M5 data -> bundle -> Run132Env -> Run136 A recipe, 512 PPO steps on CPU
python scripts/smoke_train.py --steps 512
# Continuous out-of-sample replay of the smoke checkpoint on the synthetic TEST split
python scripts/smoke_eval.py
```

The smoke scripts use [`src/gold_rl/synthetic.py`](src/gold_rl/synthetic.py), a seeded random
walk labelled `SYNTHETIC_RANDOM_WALK_NOT_MARKET_DATA`. Anything it "earns" is meaningless. It only
proves the pipeline runs end to end. To use real data, export M5 bars in the MT5 CSV layout
(`time,open,high,low,close,tick_volume,spread,real_volume`) and adapt `scripts/smoke_train.py`
with real split ranges and full step counts. A full run was 20M to 30M steps, about 60 GPU hours.

## Repository layout

```
src/gold_rl/                  core package (module names kept from the original research repo)
  transformer.py              features, heuristic labels, normalisation stats, bundle I/O
  run131_feature_engine.py    M5 grid validation, gap bookkeeping, M15 aggregation, stable rolling std
  revival.py                  RevivalEnv simulator, rule teacher, masks, PnL and cost accounting
  run131_env.py               train-boundary guard and frozen teacher medians
  run132_risk_observation.py  Run132Env: ATR/stop policy channel (latest env)
  session_breakdown_setup.py  causal session-breakout setup used by the env
  reward_v1.py                decomposed reward
  policy_v1.py                recurrent multi-head actor-critic
  enhanced_vecnormalize.py    grouped observation normaliser
  train_recurrent_ppo_v1.py   recurrent PPO trainer and CLI
  eval.py                     evaluation, including the canonical continuous replay
  extracted_helpers.py        three helpers copied verbatim from excluded modules
  synthetic.py                SYNTHETIC data generator (added)
configs/                      effective Run136 A training recipe, M5 dataset build config
scripts/                      smoke_train.py, smoke_eval.py (added)
experiments/long_offer_benchmark/   sealed entry-offer benchmark: code, protocol, results, tests
tests/                        unit and integration tests (synthetic fixtures)
docs/SPEC_v0.md               original v0 design spec (Portuguese)
```

## What is and is not verified

Verified by running it in this repository (Windows 11, Python 3.14.3, torch 2.11 run on CPU, numpy 2.4):

- `python -m pytest -q`: **2108 passed, 0 failed, 0 skipped** in about 45 s, offline, synthetic
  data only.
- `python scripts/smoke_train.py --steps 512`: built a synthetic bundle, trained the Run136 A
  recipe with `Run132Env` for 512 steps (2 PPO updates) on CPU and saved a checkpoint.
- `python scripts/smoke_eval.py`: replayed that checkpoint continuously over the synthetic TEST
  split, and the ledger and equity reconciliation checks passed.

Not verified here:

- None of the results in the Results section were re-run for this repository. They are copied
  from the project's sealed result files, which were produced on the private dataset with
  trained weights. Neither the data nor the weights are published.
- Behaviour at full scale (20M to 30M steps, CUDA) was not re-run here.
- `eval.py` still contains the Run131/Run132 weekly-screening CLI. It imports run-preparation
  modules that are not part of this repository, so that CLI path does not run here. The
  continuous replay used for the reported results does run.
- The entry-offer benchmark's `--mode run` expects the private bundle and a git-committed plan
  (its sealing guard). Its tests run on synthetic data.

---

<a name="português"></a>

# Pesquisa de RL para trading de ouro

PPO recorrente com múltiplas heads para operações intraday em ouro (XAUUSD, barras de 5
minutos), com um "teacher" baseado em regras, um ambiente de simulação próprio e um protocolo
selado de avaliação fora da amostra.

> **Projeto de pesquisa.** Isto não é recomendação financeira nem produto de trading. Todos os
> números abaixo vêm de backtests offline em dados históricos. Nada aqui afirma desempenho em
> conta real ou futura, e o holdout mostra que o modelo do lado comprado **não** generalizou.

## O problema

Um agente de aprendizado por reforço consegue melhorar uma estratégia intraday simples, baseada
em regras, para ouro? As regras propõem entradas com bracket fixo de 16 pontos de stop e 42 de
alvo. O agente decide quais propostas aceitar e quando fechar, com até duas posições simultâneas
de 0,01 lote. A pergunta da pesquisa é se o agente agrega valor depois dos custos **em dados que
nunca viu**. A resposta curta deste projeto: no lado comprado, não. No vendido, só um checkpoint
agregou.

## Arquitetura

```mermaid
flowchart LR
    A[Export M5 OHLCV da corretora<br/>privado, não incluído] --> B[run131_feature_engine<br/>grade M5, gaps, agregação M15]
    B --> C[transformer<br/>features, labels heurísticos,<br/>estatísticas só do TRAIN]
    C --> D[(bundle .npz<br/>+ metadata.json)]
    D --> E[RevivalEnv / Run132Env<br/>2 slots, SL/TP, máscaras,<br/>custo, teacher de regras]
    E -- observação --> N[EnhancedVecNormalize<br/>estatística por grupo, clipping]
    N --> P[PolicyV1<br/>núcleo recorrente + heads de<br/>entrada e gestão + crítico]
    P -- ações --> E
    E -- eventos --> R[reward_v1<br/>delta de equity com clip]
    R --> T[RecurrentPPOTrainer<br/>PPO + supervisão do teacher decrescente]
    E -- alvos do teacher --> T
    T --> P
    P --> V[eval.continuous_walk<br/>replay contínuo fora da amostra]
```

| Etapa | Módulo (`src/gold_rl/`) | O que faz |
|---|---|---|
| Dados e features | `run131_feature_engine.py`, `transformer.py` | Valida a grade M5 e registra os gaps, agrega barras M15 completas e depois monta 8 micro features por barra numa janela de 72 barras, 39 indicadores (volatilidade, eficiência, tendência, momentum, estrutura, participação), 10 features de horário e sessão, contexto multi-timeframe e labels semânticos heurísticos. As estatísticas de normalização usam só linhas do TRAIN. |
| Ambiente | `revival.py`, `run131_env.py`, `run132_risk_observation.py`, `session_breakdown_setup.py` | Simulador barra a barra com dois slots, bracket fixo, tempo máximo de posição, máscaras de ação e um "teacher" determinístico de regras. O `Run132Env` (versão mais recente) troca um canal por ATR/stop e mantém intactos os arrays do bundle. |
| Recompensa | `reward_v1.py` | Recompensa decomposta, com breakdown completo. A receita atual usa o delta de equity marcado a mercado com clip (escala 0,003, clip 0,12) e zera a maior parte dos termos de shaping. |
| Política | `policy_v1.py` | Ator-crítico recorrente com múltiplas heads. O núcleo atual é uma CIFG-LSTM residual de 2 camadas. A configuração chama de `xlstm`, mas o próprio código diz que não é o xLSTM do artigo. Tem heads operacionais de entrada e de gestão e um crítico GRU separado. Ações inválidas são removidas por mascaramento de logits. |
| Normalizador | `enhanced_vecnormalize.py` | Estatística por grupo de features com clipping robusto. Pode ser congelado na avaliação. |
| Treino | `train_recurrent_ppo_v1.py` | PPO recorrente com um ambiente, LR adaptativo e early stop por KL. A imitação supervisionada do teacher entra como losses auxiliares de cross-entropy: o coeficiente de entrada começa em 0,04 e decai a zero até 2M passos (um gate de competência pode reativar 0,001 se a política parar de agir), e o de gestão decai de 0,004 para 0,0015 até 3M passos. |
| Avaliação | `eval.py` | Replay contínuo canônico (`continuous_walk`) com normalizador congelado e ações determinísticas. Reconcilia o ledger com a curva de equity e marca as posições abertas no fim. |

A configuração efetiva completa (482 campos) do treino comprado mais recente está em
[`configs/run136a_long_recipe.json`](configs/run136a_long_recipe.json). A do dataset está em
[`configs/run132_m5_dataset_config.json`](configs/run132_m5_dataset_config.json).

**Partes supervisionadas.** A arquitetura atual não tem um modelo supervisionado separado no
caminho de decisão. A supervisão vem das losses de imitação do teacher dentro do treinador PPO.
Existe no ambiente um classificador de "late give-back" treinado à parte, mas a receita atual o
roda só como telemetria (`sft_late_giveback_operational=false`). Os pesos e o script de treino
dele não estão incluídos, e o ambiente registra `checkpoint_missing` e segue sem ele.

## Decisões de design para discutir

1. **O agente filtra um teacher de regras em vez de operar livre.** As entradas são mascaradas
   para só existir onde o teacher determinístico tem sinal acionável. O PPO aprende a aceitar
   ou pular essas propostas e a gerenciar as saídas. Isso reduz o espaço de ações o bastante
   para o aprendizado ser viável com um único ambiente, mas também limita o que o agente pode
   fazer. O benchmark final mostrou que as entradas do teacher não são melhores que entradas
   aleatórias.
2. **Primeiro imitação, depois RL.** Uma cross-entropy em direção ao teacher faz a política agir
   logo no início do treino. Ela decai a zero até 2M passos para o PPO não ficar preso ao
   teacher. Um gate de competência reativa um coeficiente pequeno se a política parar de agir.
3. **A recompensa evoluiu de complexa para simples.** O spec v0
   ([`docs/SPEC_v0.md`](docs/SPEC_v0.md)) tinha uns dez termos de shaping (qualidade de saída,
   churn, reentrada, hedge). A receita atual mantém o código da recompensa decomposta, mas zera
   a maior parte desses termos e recompensa um delta de equity com clip, de modo que o sinal de
   treino é a mesma grandeza que a avaliação mede (PnL líquido depois dos custos).
4. **Estado explícito das posições para as heads de gestão.** As features de cada slot (lado,
   idade, PnL, MFE/MAE, cooldown) entram direto nas heads de gestão, em vez de serem inferidas
   pela memória recorrente.
5. **Causalidade por construção.** O contexto de timeframe maior usa só candles fechados, e os
   labels são gerados só dentro do TRAIN. Há testes de causalidade sob perturbação do futuro e
   de "candle em formação nunca vaza".
6. **Avaliação como protocolo selado.** Listas de checkpoints, janelas, estatísticas e regras de
   decisão são fixadas e têm hash calculado antes de qualquer preço novo ser lido. Um portão
   de paridade precisa reproduzir bit a bit o resultado em cache antes de qualquer número novo.

## Metodologia de validação

- **Ativo e dados:** barras M5 de GOLD/XAUUSD exportadas do MT5 de uma corretora, no relógio
  cru da corretora. O dataset do lado comprado vai de jun/2014 a ago/2026. O do vendido começa
  em abr/2024.
- **Splits temporais, nunca aleatórios:** no lado comprado, TRAIN de 2014-06 a 2026-05-29,
  seguido de janelas de desenvolvimento. As semanas de 1/jun a 28/ago/2026 (13 semanas) serviram
  para **escolher** checkpoints, então estão dentro da amostra para a seleção.
- **Teste fora da amostra (holdout):** nove semanas completas, de 7/set a 6/nov/2026, montadas só
  com linhas que não existiam em nenhum dataset antes de o protocolo ser selado. Foi avaliado uma
  vez, sem nova seleção.
- **População, não um checkpoint:** cada lado reporta a distribuição dos 81 checkpoints dos
  últimos 2M passos, o checkpoint escolhido antes e uma correlação de postos entre o resultado na
  janela de seleção e no holdout (bootstrap circular em blocos de 8 checkpoints, 5.000 sorteios)
  para testar se a seleção trazia informação.
- **Replay contínuo:** um episódio na janela inteira, sem reset semanal, com normalizador
  congelado, ações determinísticas e posições abertas marcadas a mercado no fim, menos uma
  reserva de custo de saída.
- **Estudos estilo walk-forward:** o estudo de filtro de regime escolhe o parâmetro de cada ano
  usando só anos anteriores (o código dele não está incluído, só o resultado). O benchmark de
  ofertas de entrada usa controles aleatórios pareados ano a ano e placebo max-T por família; o
  código, o protocolo e os testes estão em
  [`experiments/long_offer_benchmark`](experiments/long_offer_benchmark).

**Custos e execução: o que é e o que não é modelado**

| Modelado | Não modelado |
|---|---|
| Custo fixo de ida e volta de 0,20 ponto por trade (0,20 USD por 0,01 lote), descontado do PnL realizado | Spread variável na execução. Os canais de spread na observação são zerados (premissa de conta RAW). O spec v0 não tinha custo nenhum; a versão atual cobra os 0,20 fixos |
| Decisão no fechamento da barra, execução na abertura da barra seguinte | Slippage além do custo fixo, latência, execução parcial |
| Stop e alvo pela máxima/mínima da barra, stop primeiro quando os dois são tocados na mesma barra | Gap atravessando a barreira: a execução sai no preço da barreira, o que é otimista |
| Tempo máximo de 288 barras (24 h) aplicado | Swap / financiamento overnight |
| Lote fixo de 0,01 por slot, no máximo dois slots | Dimensionamento de posição, margem, risco da conta |

## Resultados

Todos os valores são **USD líquidos para posições de 0,01 lote** (1 ponto = 1 USD), de replays
offline. Incluem o custo fixo de 0,20 e usam o replay contínuo descrito acima. **Não há Sharpe**
porque o projeto não calculava esse índice. Drawdown (DD) é a maior queda de pico a vale da curva
de equity marcada barra a barra. PF é o profit factor dos trades fechados.

### Resultado principal: holdout selado (9 semanas, 2026-09-07 a 2026-11-06)

**Lado comprado, Run136 braço A** (81 checkpoints entre 28M e 30M passos de treino):

| | Holdout, 9 semanas | Janela de seleção, 13 semanas (dentro da amostra para a seleção) |
|---|---:|---:|
| Net médio dos 81 checkpoints | **-216,37** | +32,19 |
| Net mediano | -226,89 | +41,70 |
| Checkpoints com net positivo | **3,7%** (3 de 81) | 67,9% |
| DD mediano | 263,40 | 200,30 |
| Trades (mediana) | 39 | 61 |
| Checkpoint escolhido antes (o melhor na janela de seleção) | **-216,58**, DD 233,68, PF 0,34, 28 trades, acerto 10,7% | +304,41, DD 90,75, 44 trades |
| Checkpoint final de 30M | +45,55, DD 76,64, 15 trades | -38,52 |
| Só o teacher de regras | -807,94, DD 935,75, 101 trades | - |

**Lado vendido, Run133** (81 checkpoints entre 18M e 20M passos):

| | Holdout, 9 semanas | Janela de seleção, 13 semanas |
|---|---:|---:|
| Net médio dos 81 checkpoints | **-7,72** | +272,68 |
| Checkpoints com net positivo | 45,7% | 88,9% |
| DD mediano / trades medianos | 253,77 / 97 | 259,39 / 132 |
| Checkpoint escolhido antes (13,6M passos, fora da janela dos 81) | **+209,56**, DD 188,37, PF 1,24, 110 trades, acerto 50,0% | +791,35 |

**Leitura.** A vantagem aparente do agente comprado sumiu fora da amostra: o checkpoint que era o
melhor na janela de seleção virou um checkpoint típico, e perdedor. A correlação de postos entre
seleção e holdout foi fracamente positiva no lado comprado (Spearman +0,34, IC95 [+0,03; +0,52]).
Uma análise exploratória posterior mostrou que isso vem da persistência da **frequência** de
trades, não da qualidade por trade: checkpoints que operam menos perdem menos. No lado vendido, a
seleção não trouxe informação (Spearman -0,10, IC95 [-0,34; +0,14]). O checkpoint médio ficou
perto de zero (45,7% positivos). O checkpoint escolhido antes ficou positivo e perto do topo da
janela (percentil 96), mas rendeu cerca de 38% do ritmo semanal que mostrou na janela em que foi
escolhido. É um checkpoint só, não evidência de vantagem confiável. O ouro caiu cerca de 8% no período do holdout, então uma janela de
nove semanas representa um único regime de mercado.

### O que não funcionou

| Estudo | Pergunta | Resultado |
|---|---|---|
| Benchmark de ofertas de entrada ([`experiments/long_offer_benchmark`](experiments/long_offer_benchmark)) | Alguma de 74 regras causais de compra predeclaradas (8 famílias) supera compras aleatórias pareadas, ano a ano, de 2014 a mai/2026? | **Não.** Nenhuma passou nos portões. A maior estatística t (+2,40) é igual ao máximo médio que o acaso produz (média do placebo +2,41, p95 +3,57). As entradas do próprio teacher: +0,012 R de excesso sobre compras aleatórias pareadas, positivas em 5 de 13 anos. |
| Média de pesos de checkpoints vizinhos | A variação entre checkpoints é ruído em torno de um centro melhor? | **Não.** A política com pesos médios superou a mediana dos membros em 4 de 10 janelas de passos (eram necessárias 8). |
| Teacher contra PPO na janela de 13 semanas | O PPO destrói valor que o teacher tinha? | **Não, a janela era hostil.** Teacher -150,51 (DD 705,05, 181 trades, acerto 23,8%). Mediana de 801 checkpoints PPO de 10M a 30M passos: -35,26. Média -40,93, com 38,5% positivos. |
| Filtro de exposição por regime lento (tendência do ouro em 4 a 52 semanas, escolhida a cada ano só com dados passados) | Vetar compras em tendência fraca melhora o teacher? | **Não avançar.** Falhou em 4 de 6 portões predeclarados, inclusive num placebo dentro de cada ano (p = 0,65). |

Estes resultados não podem ser reproduzidos só com este repositório, porque dependem dos dados
privados da corretora e dos pesos treinados, que não são publicados. O código que os produziu
(`eval.continuous_walk`, o ambiente e o treinador) está incluído e testado.

## Como rodar

Requer Python 3.11+ (desenvolvido em 3.14). Depois de instalar os pacotes, não precisa de GPU
nem de rede.

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Suíte de testes offline completa (só dados sintéticos)
python -m pytest -q

# Smoke run: M5 sintético -> bundle -> Run132Env -> receita Run136 A, 512 passos PPO em CPU
python scripts/smoke_train.py --steps 512
# Replay contínuo fora da amostra do checkpoint do smoke no split TEST sintético
python scripts/smoke_eval.py
```

Os scripts de smoke usam [`src/gold_rl/synthetic.py`](src/gold_rl/synthetic.py), um passeio
aleatório com semente fixa e o rótulo `SYNTHETIC_RANDOM_WALK_NOT_MARKET_DATA`. O que ele "ganha"
não significa nada. Serve só para provar que o pipeline roda de ponta a ponta. Para usar dados
reais, exporte barras M5 no layout CSV do MT5
(`time,open,high,low,close,tick_volume,spread,real_volume`) e adapte `scripts/smoke_train.py`
com os splits reais e o número completo de passos. Um treino completo tinha de 20M a 30M passos,
cerca de 60 horas de GPU.

## Estrutura do repositório

```
src/gold_rl/                  pacote principal (nomes dos módulos mantidos do repositório original)
  transformer.py              features, labels heurísticos, estatísticas de normalização, I/O do bundle
  run131_feature_engine.py    validação da grade M5, gaps, agregação M15, desvio padrão móvel estável
  revival.py                  simulador RevivalEnv, teacher de regras, máscaras, PnL e custos
  run131_env.py               guarda da fronteira do TRAIN e medianas congeladas do teacher
  run132_risk_observation.py  Run132Env: canal ATR/stop para a política (ambiente mais recente)
  session_breakdown_setup.py  setup causal de rompimento de sessão usado pelo ambiente
  reward_v1.py                recompensa decomposta
  policy_v1.py                ator-crítico recorrente com múltiplas heads
  enhanced_vecnormalize.py    normalizador por grupo de features
  train_recurrent_ppo_v1.py   treinador PPO recorrente e CLI
  eval.py                     avaliação, incluindo o replay contínuo canônico
  extracted_helpers.py        três funções copiadas literalmente de módulos excluídos
  synthetic.py                gerador de dados SINTÉTICOS (adicionado)
configs/                      receita efetiva de treino Run136 A, configuração do dataset M5
scripts/                      smoke_train.py, smoke_eval.py (adicionados)
experiments/long_offer_benchmark/   benchmark selado de ofertas de entrada: código, protocolo, resultados, testes
tests/                        testes unitários e de integração (fixtures sintéticas)
docs/SPEC_v0.md               spec de design v0 original (em português)
```

## O que foi e o que não foi verificado

Verificado rodando neste repositório (Windows 11, Python 3.14.3, torch 2.11 rodando em CPU, numpy 2.4):

- `python -m pytest -q`: **2108 passaram, 0 falharam, 0 pulados**, em cerca de 45 s, offline,
  só com dados sintéticos.
- `python scripts/smoke_train.py --steps 512`: montou um bundle sintético, treinou a receita
  Run136 A com `Run132Env` por 512 passos (2 updates PPO) em CPU e salvou um checkpoint.
- `python scripts/smoke_eval.py`: fez o replay contínuo desse checkpoint no split TEST sintético,
  e as conferências de reconciliação entre ledger e equity passaram.

Não verificado aqui:

- Nenhum número da seção Resultados foi rodado de novo para este repositório. Eles foram
  copiados dos arquivos de resultado selados do projeto, produzidos com o dataset privado e os
  pesos treinados. Nem os dados nem os pesos são publicados.
- O comportamento em escala completa (20M a 30M passos, CUDA) não foi rodado de novo aqui.
- O `eval.py` ainda tem a CLI de triagem semanal das Run131/Run132. Ela importa módulos de
  preparação das runs que não fazem parte deste repositório, então esse caminho da CLI não roda
  aqui. O replay contínuo usado nos resultados reportados roda.
- O `--mode run` do benchmark de ofertas espera o bundle privado e um plano commitado no git
  (a guarda de selagem dele). Os testes do benchmark rodam com dados sintéticos.
