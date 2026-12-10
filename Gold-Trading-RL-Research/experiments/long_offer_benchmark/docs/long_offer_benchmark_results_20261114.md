# Long offer benchmark: resultados (gerado pelo run)

Veredito: **NO_OFFER_BEATS_RANDOM**. Commit a61789c0d6bfdf1873b58442f7bdf6249ee9828b.

DEV = TRAIN da Run132 (2014..2026-05). Excesso contra compras aleatorias pareadas por (ano, hora, terco de ATR). Nao e promocao nem decisao de treino.

| Regra | n | Anos eleg. | Anos + | S fixo | IC95 S | S ATR | T | p_fw | Gates |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| F7_H00 | 397 | 2 | 2 | +0.089 | [+0.084; +0.093] | +0.148 | n/a | n/a | 01011 |
| F1_H4_N55 | 1686 | 12 | 7 | +0.079 | [+0.007; +0.152] | +0.146 | +2.05 | +0.6963 | 010111 |
| F1_H1_N24 | 4383 | 13 | 11 | +0.062 | [+0.017; +0.121] | +0.107 | +2.18 | +0.6114 | 110111 |
| F1_H1_N72 | 2622 | 13 | 7 | +0.059 | [+0.000; +0.120] | +0.120 | +1.86 | +0.8132 | 010111 |
| F1_M5_N288 | 4267 | 13 | 10 | +0.053 | [+0.012; +0.104] | +0.091 | +2.12 | +0.6384 | 110111 |
| F1_H4_N20 | 2534 | 13 | 9 | +0.044 | [-0.018; +0.105] | +0.077 | +1.32 | +0.9970 | 000111 |
| F1_D1_N20 | 1000 | 11 | 7 | +0.043 | [-0.064; +0.146] | +0.214 | +0.75 | +1.0000 | 000111 |
| F7_H20 | 3026 | 13 | 11 | +0.038 | [+0.011; +0.072] | +0.063 | +2.35 | +0.4715 | 10011 |
| F1_H4_N10 | 3511 | 13 | 9 | +0.035 | [-0.007; +0.074] | +0.064 | +1.59 | +0.9500 | 000111 |
| F7_H21 | 3012 | 13 | 10 | +0.033 | [+0.009; +0.064] | +0.058 | +2.26 | +0.5455 | 10011 |
| F7_H22 | 2980 | 13 | 10 | +0.033 | [+0.002; +0.085] | +0.072 | +1.36 | +0.9900 | 10011 |
| F1_D1_N10 | 1403 | 12 | 6 | +0.031 | [-0.028; +0.090] | +0.186 | +0.98 | +1.0000 | 000111 |
| F6_HIGH | 3865 | 13 | 7 | +0.028 | [-0.009; +0.068] | +0.071 | +1.34 | +0.9920 | 00011 |
| F7_H18 | 3082 | 13 | 10 | +0.026 | [+0.006; +0.046] | +0.037 | +2.40 | +0.4406 | 10011 |
| F7_H23 | 2787 | 13 | 10 | +0.024 | [+0.006; +0.046] | +0.048 | +2.20 | +0.5934 | 10011 |
| REF_TEACHER | 4509 | 13 | 5 | +0.012 | [-0.010; +0.036] | +0.040 | +0.95 | +1.0000 | referencia |

Colunas de gates na ordem G1..G6 (G6 so para F1..F5).
Familia do G3 (max-T studentizado): 73 regras; placebo max-T media +2.41, p95 +3.57.

Melhor regra por familia (S fixo):

- F1: F1_H4_N55 S=+0.079
- F2: F2_H1_E50_200_K3 S=+0.009
- F3: F3_N48_Q2.0 S=+0.012
- F4: F4_N240_K2.5_RAW S=-0.001
- F5: F5_S1000_R30_W120 S=-0.008
- F6: F6_HIGH S=+0.028
- F7: F7_H00 S=+0.089
- F8: F8_DOWN S=+0.016

LATER (LATER: consumed windows, descriptive, not confirmation), controle R fixo medio -0.072:

| Regra | n | R fixo | excesso fixo | R ATR | excesso ATR |
|---|---:|---:|---:|---:|---:|
| F7_H00 | 5 | -1.012 | -0.952 | -1.021 | -0.886 |
| REF_TEACHER | 279 | -0.194 | -0.121 | -0.155 | -0.066 |

Limites: um unico ativo; primeiro toque sem gestao; custo fixo 0,20; multiplicidade tratada so pelo placebo de estatistica maxima; janelas LATER ja consumidas; nenhuma promocao nem decisao de treino.

Detalhes: analysis/long_offer_benchmark_20261114/RESULTS.json.
