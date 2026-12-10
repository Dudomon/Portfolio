# Long offer benchmark - protocolo (2026-11-14)

Status: PROTOCOLO PREDECLARADO, selado por `--mode prepare` em
`run_versions/long_offer_benchmark_20261114.json` antes de qualquer resultado. Offline, CPU,
sem policy, PPO, torch, MT5 ou processo. Origem: uma analise forense interna (nao publicada)
indicando que a oferta do teacher LONG nao supera compras aleatorias no bracket 16/42.

## Objetivo

Existe ALGUMA regra causal de entrada comprada no GOLD M5 que supere compras aleatorias
pareadas, ano a ano, no bracket implantado 16/42? Busca predeclarada com controle de
multiplicidade familywise (placebo de estatistica maxima).

## Dados

`data/holdout_20261113/long/dataset_bundle.npz` (sha256 selado), colunas `time_real` (epoch
cru da corretora, abertura da barra M5), `open/high/low/close`, `atr14_points`, `valid_mask`.

- DEV: indices `< 846718` (fronteira TRAIN da Run132; conferido: barra 846717 em 2026-05-29 e
  846718 em/apos 2026-06-01). Anos 2014..2026 pelo calendario de `time_real`.
- LATER: `[2026-06-01, 2026-08-29)` e `[2026-09-07, 2026-11-07)` cru. Janelas ja consumidas,
  lidas somente depois de `VERDICT.json` gravado, apenas para regras aprovadas (ou a melhor por
  S, se nenhuma passar) e para a referencia do teacher. Descritivo, nao confirmacao.

## Resultado de uma entrada

Sinal no fechamento da barra i, entrada em `open[i+1]`. Pulada se i+1 fora, `valid_mask`
falso em i ou i+1, ATR14[i] nao finito ou <= 0, ou se o horizonte i+288 cruza o fim do split.
Primeiro toque nas barras i+1..i+288, stop primeiro em empate na mesma barra, preenchimento no
nivel; senao fecha no close de i+288. So compra, custo 0,20 ponto. Geometrias: FIXA (primaria)
stop 16 / alvo 42; ATR (secundaria) stop 3,5*ATR14[i] / alvo 9,1875*ATR14[i]. R = pnl/stop. A
populacao de controle e "comprar em toda barra elegivel".

## Regras (74 candidatas a gate)

Todas causais; timeframes maiores por `floor(time_real/TF)` cru, so baldes completos (balde
anterior ao da barra, ou o proprio quando `time_real[i]+300 >=` fim do balde). Sinal por borda
(so na primeira barra em que a condicao fica verdadeira) e espacamento minimo de 12 barras.

- F1 (11) Donchian: close M5 > maior high dos N baldes completos anteriores de TF;
  (M5,48),(M5,144),(M5,288),(H1,24),(H1,72),(H4,10),(H4,20),(H4,55),(D1,5),(D1,10),(D1,20).
- F2 (8) pullback em alta: EMA rapida > lenta nos closes completos de TF, (H1,20,50),
  (H1,50,200),(H4,20,50),(H4,50,200); gatilho close M5 cruza acima da EMA20 M5 apos k>=3 ou 12
  closes abaixo.
- F3 (8) momentum: close[i]-close[i-n] > q*ATR14[i]*sqrt(n/14), n 12/48/144/288, q 1/2.
- F4 (8) reversao: cruza abaixo de SMA_n - k*STD_n (n 48/240, k 2,0/2,5, desvio populacional)
  e sinal no primeiro close de volta acima da banda em ate 48 barras; sem filtro e com H4
  EMA50 > EMA200.
- F5 (8) rompimento de abertura: sessoes 10:00 e 16:30 do relogio do servidor, faixa dos
  primeiros 30/60 min (todas as barras presentes), primeiro close acima da maxima em 120/240 min.
- F6 (3) rompimento de 48 barras com ATR14[i]/mediana(ATR14 das 5760 anteriores) < 0,7,
  [0,7;1,3] ou > 1,3.
- F7 (24) relogio: barra que abre em hh:00, uma por dia.
- F8 (4) estado diario na primeira barra valida do dia: D1 anterior de alta, de baixa, tres
  closes D1 subindo, tres caindo.
- REF teacher (referencia, nunca candidata): sinal = barra de entrada - 1 dos ledgers
  `A_ledger.json` (DEV), `teacher_13w` e `holdout_eval long teacher` (LATER), casados por
  timestamp exato.

## Controle pareado e estatistica

Celulas por ano: hora do servidor da barra de sinal x terco de ATR14 entre as barras elegiveis
do ano (F7: so o terco). `excess_y = media R dos sinais - soma(fracao na celula * media R de
todas as barras elegiveis da celula)`. Ano elegivel com >= 30 sinais. `S` = media simples de
`excess_y` nos anos elegiveis (FIXA); idem na geometria ATR.

## Gates (DEV)

- G1: >= 11 anos elegiveis e excesso > 0 em >= 10 (FIXA).
- G2: S >= +0,05 R.
- G3: p familywise <= 0,05 pelo max-T studentizado (FIXA). `T = media(excess_y) /
  (desvio(excess_y, ddof=1)/sqrt(k))` nos k anos elegiveis; indefinido se k < 11 ou desvio 0
  (desvio <= 1e-12 R, ruido de ponto flutuante). Familia = candidatas cujos sinais OBSERVADOS (sem rotacao) dao media
  >= 50 sinais por ano elegivel e >= 11 anos elegiveis; decidida uma vez, so por contagens, e
  gravada nos resultados; fora da familia p_fw = None e G3 reprova. Placebo = rotacao circular
  comum das regras da familia na sequencia de barras elegiveis, deslocamento uniforme em
  [2016, n-2016], 1000 sorteios, semente fixa; em cada sorteio T de cada regra da familia e
  recalculado (k < 11 ou desvio 0 vale -inf) e `maxima[t]` = maior T;
  `p = (1 + #sorteios com maxima >= T_obs)/(1001)`. A REF recebe T e p contra os mesmos maxima.
- G4: media >= 50 sinais por ano elegivel.
- G5: S na geometria ATR > 0.
- G6 (F1..F5): outra regra da familia com S > 0 e excesso > 0 em >= 8 anos.

Veredito `OFFER_BEATS_RANDOM` se alguma candidata passa todos os gates aplicaveis, senao
`NO_OFFER_BEATS_RANDOM`. Relatorio por regra: n, anos elegiveis, anos positivos, S fixo/ATR,
IC95 bootstrap de S por anos (10000, semente fixa), T, p_fw, pertencimento a familia do G3 e
ranking por S; tamanho da familia e media/p95 do max-T placebo; a linha REF com as mesmas
estatisticas.

## Limites

Um ativo; primeiro toque sem gestao; custo fixo 0,20; multiplicidade so pelo placebo de maximo;
janelas LATER consumidas; nenhuma promocao ou decisao de treino.

## Comandos

```
python -B long_offer_benchmark.py --mode prepare
python -B long_offer_benchmark.py --mode verify [--no-git]
python -B long_offer_benchmark.py --mode plan
python -B -u long_offer_benchmark.py --mode run --confirm RUN_LONG_OFFER_BENCHMARK_20261114
python -B -m pytest -q tests/test_long_offer_benchmark.py
```

`run` exige plano e fontes commitados iguais em disco/index/HEAD. Saidas em
`analysis/long_offer_benchmark_20261114/` (ignorado pelo git), resumo em
`run_versions/long_offer_benchmark_results_20261114.json` e
`docs/long_offer_benchmark_results_20261114.md`, gravados somente pelo `run`.
