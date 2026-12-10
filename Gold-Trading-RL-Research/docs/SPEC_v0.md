> Original v0 design spec of the project, kept in its original language (Portuguese).
> It describes the first generation (M1 bars, LSTM+GRU, shaped reward). The current
> generation differs; see the README sections "Architecture" and "Design decisions".

# Revival AI Spec v0

## Objetivo

Reconstruir a IA de trading original em uma base nova, simples e iterável, focada em `XAUUSD` no timeframe `1m`, com:

- ambiente de treino/simulação em `revival.py`
- pipeline de dados e features em `transformer.py`
- reward system em `reward_v1.py`
- policy recorrente multi-head em `policy.py`

O objetivo do `v0` não é maximizar performance imediatamente. O objetivo é reerguer a arquitetura com:

- contratos claros entre módulos
- logging total em `JSONL`
- comportamento reproduzível
- espaço para refinar reward, labels e features com base nos primeiros runs

## Mercado e execução

- Ativo: `XAUUSD`
- Timeframe operacional: `1m`
- Fonte de dados: `MT5`
- Volume inicial por slot: `0.01` lote
- Dois slots de posição: `pos1` e `pos2`
- Hedge permitido: os dois slots podem ficar em lados opostos
- Spread/custo no `v0`: desabilitado
- Slippage: não modelado inicialmente, mas a interface do ambiente deve aceitar isso depois

### Convenção financeira v0

No ambiente, a relação operacional inicial será parametrizada para refletir o que você descreveu:

- `1 ponto` com `0.01` lote = `1 USD`

Isso não deve ficar hardcoded na lógica central. Deve existir como parâmetro de configuração para permitir ajuste posterior caso a definição de "ponto" no dataset real venha diferente.

## Arquivos

### `revival.py`

Responsável por:

- carregar dataset transformado
- simular cada barra
- montar observação
- aplicar máscaras de ação
- executar ações
- manter estado das posições
- calcular reward via `reward_v1.py`
- emitir logs `JSONL`

### `transformer.py`

Responsável por:

- importar/exportar dataset canônico
- limpeza e validação temporal
- criação de features
- normalização das observações
- geração de targets auxiliares
- geração de labels heurísticas para heads semânticas

### `reward_v1.py`

Responsável por:

- calcular reward densa
- manter reward pequena e não normalizada
- decompor reward por componente
- expor breakdown completo para logging

### `policy.py`

Responsável por:

- backbone recorrente
- fusão de contexto de mercado e estado das posições
- heads operacionais e semânticas
- oracle head auxiliar
- aplicação de `logit masking`

## Arquitetura da policy

### Backbone

`policy.py` terá:

- `1` camada `LSTM`
- `1` camada `GRU`
- tronco compartilhado

### Heads

Total de `5` heads:

1. `entry_operational_head`
2. `entry_semantic_head`
3. `management_operational_head`
4. `management_semantic_head`
5. `oracle_head`

### Espaços de saída

#### `entry_operational_head`

- `short`
- `hold`
- `buy`

#### `entry_semantic_head`

Classes iniciais propostas:

- `breakout_expansion`
- `trend_pullback`
- `continuation_momentum`
- `reversal_rejection`
- `range_reversion`
- `hedge_probe`
- `no_edge`

#### `management_operational_head`

- `hold`
- `close_pos1`
- `close_pos2`

#### `management_semantic_head`

Classes iniciais propostas:

- `take_profit`
- `stop_out`
- `time_decay`
- `regime_flip`
- `risk_cut`
- `hedge_complete`
- `no_exit`

#### `oracle_head`

Tarefa auxiliar para melhorar representação:

- prever o regime futuro em `15` barras
- classes:
  - `strong_down`
  - `down`
  - `neutral`
  - `up`
  - `strong_up`

O target será baseado no retorno futuro normalizado por `ATR`.

## Papel da oracle vs barras brutas

### Decisão do v0

Sim, o modelo ainda deve receber uma janela de barras brutas na observação.

A `oracle_head` não substitui a observação de mercado. Ela serve como tarefa auxiliar de representação. Se ela for a única responsável por "entender as barras", o backbone fica dependente de uma supervisão indireta para informação que deveria estar disponível de forma explícita na entrada.

### Conclusão prática

No `v0`:

- a observação inclui janela recente de barras e features derivadas
- a `oracle_head` ajuda o backbone a organizar melhor a representação latente
- a `oracle_head` não vira substituta da janela de barras

### Ajuste da janela

Como o sistema antigo usava `10` barras em `5m`, o equivalente informacional em `1m` é pequeno demais para o novo cenário. Então, no `v0`, a janela de barras será maior do que `10`.

Escolha inicial:

- `24` barras recentes de contexto bruto

Isso dá memória curta suficiente sem explodir dimensionalidade.

## Observação do modelo

Meta do `v0`: aproximadamente `450D`.

### Estrutura proposta

- `192D` contexto bruto de mercado
- `96D` indicadores curados
- `96D` estado das posições e risco
- `24D` contexto temporal/sessão
- `42D` contexto operacional e internos

Total: `450D`

### Bloco 1: contexto bruto de mercado (`192D`)

`24` barras x `8` features:

- retorno do close
- range normalizado
- body ratio
- upper wick ratio
- lower wick ratio
- close location value
- tick volume z-score
- retorno em relação ao `ATR`

### Bloco 2: indicadores curados (`96D`)

A ideia aqui é usar famílias complementares, evitando overlap excessivo.

#### Volatilidade

- `ATR`
- `ATR percentile`
- volatilidade realizada curta
- volatilidade realizada média
- expansão/compressão de range

#### Eficiência/regime

- `Kaufman efficiency ratio`
- `Bollinger bandwidth`
- compressão/expansão recente
- directional persistence

#### Tendência/localização

- distância para `EMA20`
- distância para `EMA50`
- distância para `EMA200`
- slope da `EMA20`
- slope da `EMA50`
- alinhamento entre médias

#### Momentum

- `RSI`
- aceleração do `RSI`
- impulso em múltiplos horizontes

#### Estrutura

- distância para máxima local
- distância para mínima local
- breakout pressure
- rejection pressure
- posição relativa no range da sessão

#### Participação

- tick volume z-score curto
- tick volume z-score médio
- mudança de participação

### Bloco 3: estado das posições e risco (`96D`)

Este bloco é obrigatório para a `management`.

Cada slot precisa ter features explícitas. A `management_head` não deve inferir estado de posição apenas pela memória recorrente.

#### Features por slot

Para `pos1` e `pos2`:

- aberta ou fechada
- lado
- idade em barras
- preço de entrada
- distância do preço atual para entrada
- pnl flutuante
- pnl flutuante normalizado por `ATR`
- mfe
- mae
- cooldown restante
- streak local de wins/losses
- tempo desde abertura
- distância até máxima favorável
- distância até mínima adversa
- flag de hedge

#### Estado global

- número de posições abertas
- exposição líquida
- exposição bruta
- drawdown corrente
- tempo desde último fechamento
- tempo desde última entrada
- streak global de wins/losses
- pressão de reentrada

### Bloco 4: contexto temporal e sessão (`24D`)

- `sin/cos` do minuto
- `sin/cos` da hora
- `sin/cos` do dia útil
- flags de sessão
- flag de overlap
- posição relativa dentro da sessão

### Bloco 5: contexto operacional e internos (`42D`)

- máscara resumida de ações válidas
- slots livres
- slots em cooldown
- duração dos cooldowns
- sinal de regime corrente
- risco corrente das posições abertas
- outputs auxiliares defasados do oracle
- features de estabilidade do normalizador

## Management recebe features das posições

Isso fica explícito no design.

### Regra

A `management_operational_head` e a `management_semantic_head` devem receber:

- representação compartilhada do backbone
- vetor explícito do estado das posições

### Forma de implementação v0

O tronco produz um `shared_state`.

Depois:

- heads de entrada usam `shared_state + contexto de mercado`
- heads de management usam `shared_state + contexto de mercado + position_state_vector`

Na prática, a `management` terá acesso direto a:

- status de cada slot
- lado
- pnl
- idade
- mfe/mae
- cooldown
- informações de hedge

Isso reduz ambiguidade e evita deixar toda a decisão de gestão dependente da memória recorrente.

## Logit masking

Aplicar máscara de logits antes do `softmax` nas heads operacionais.

### Regras mínimas do v0

- `close_pos1` inválido se `pos1` estiver vazia
- `close_pos2` inválido se `pos2` estiver vazia
- entrada inválida se não houver slot elegível
- slot em cooldown não pode receber nova entrada

### Comportamento

Se nenhuma entrada for possível:

- `entry_operational_head` deve ser efetivamente forçada para `hold`

Heads semânticas também poderão receber máscara contextual quando fizer sentido.

Exemplo:

- semântica de saída só faz sentido se houver uma saída candidata

## Cooldown por slot

O cooldown é individual por slot.

### Escada inicial

Após `win`:

- `1` win consecutiva: `5` barras
- `2` wins consecutivas: `10` barras
- `3+` wins consecutivas: `15` barras

Após `loss`:

- `1` loss consecutiva: `10` barras
- `2` losses consecutivas: `17` barras
- `3+` losses consecutivas: `25` barras

### Intenção

- desacelerar reentrada ruim após perdas
- permitir retomada mais rápida após trades bons
- manter isso por slot, não global

## Reward v1

### Princípios

- pequena
- densa
- não normalizada
- sem whitening
- com breakdown completo em log

### Componentes iniciais

- `realized_pnl_term`
- `floating_quality_term`
- `close_quality_term`
- `reentry_quality_term`
- `drawdown_penalty`
- `churn_penalty`
- `invalid_action_penalty`
- `hedge_quality_term`
- `oracle_aux_term` com peso baixo

### Filosofia

O sistema não deve recompensar atividade. Deve recompensar qualidade.

Exemplos:

- segurar posição boa pode ser positivo
- fechar cedo demais uma perna vencedora pode ser negativo
- abrir hedge inteligente pode ser positivo
- reentrar logo após perda sem edge deve ser negativo

## Heurísticas iniciais para labels semânticas

Você pediu para eu fechar isso. Então o `v0` vai usar labels heurísticas derivadas do próprio dataset. Não serão labels "verdadeiras"; serão proxies supervisionadas para organizar o espaço latente.

### `entry_semantic` heurístico

#### `breakout_expansion`

Marcar quando:

- candle rompe máxima/mínima local relevante
- range atual está acima da média recente
- fechamento ocorre próximo da extremidade do candle
- volatilidade está expandindo

#### `trend_pullback`

Marcar quando:

- há tendência definida por alinhamento e slope das médias
- preço recua contra a tendência
- recuo encontra suporte dinâmico ou compressão
- entrada ocorre a favor da tendência dominante

#### `continuation_momentum`

Marcar quando:

- retorno direcional já está ativo
- persistência direcional é alta
- não há sinal forte de exaustão

#### `reversal_rejection`

Marcar quando:

- há rejeição forte de extrema
- wick dominante
- perda de continuidade após extensão
- reversão local confirmada por fechamento e estrutura

#### `range_reversion`

Marcar quando:

- regime lateral/compressão
- preço encosta em extremo local ou de sessão
- há rejeição e retorno ao miolo do range

#### `hedge_probe`

Marcar quando:

- já existe posição aberta em um lado
- nova entrada oposta surge em contexto de exaustão, compressão ou mudança de regime
- alvo esperado é proteção tática, não reversão completa

#### `no_edge`

Marcar quando nenhuma heurística acima tiver confiança suficiente.

### `management_semantic` heurístico

#### `take_profit`

Marcar quando:

- saída acontece com pnl positivo
- preço atinge extensão favorável relevante
- há desaceleração após impulso

#### `stop_out`

Marcar quando:

- saída ocorre com deterioração clara da tese
- pnl adverso relevante
- expansão contra a posição

#### `time_decay`

Marcar quando:

- posição está velha
- tese não desenvolveu
- custo de oportunidade aumenta

#### `regime_flip`

Marcar quando:

- métricas de regime mudam
- momentum, slope e estrutura deixam de apoiar a posição

#### `risk_cut`

Marcar quando:

- exposição agregada ficou inadequada
- drawdown local/global piora
- hedge ou posição correlata exigem redução

#### `hedge_complete`

Marcar quando:

- a perna de hedge cumpriu sua função
- risco foi amortecido
- a posição oposta pode ser encerrada

#### `no_exit`

Marcar quando não houver evidência suficiente para saída.

### Observação importante

Essas heurísticas são apenas o ponto de partida do `v0`.

Elas devem:

- gerar labels com score de confiança
- permitir logging do motivo heurístico
- ser fáceis de auditar e trocar depois

## Normalização das observações

### Requisito

Usar um `enhanced VecNormalize` que não achate a dinâmica em treinos longos.

### Comportamento desejado

- estatísticas por grupo de feature
- atualização via `EMA`, não apenas média global acumulada
- clipping robusto
- suporte a freeze em avaliação
- possibilidade de reset controlado de estatísticas por regime ou fase de treino no futuro

### Grupos de normalização

- barras brutas
- indicadores
- estado de posição
- tempo/sessão
- internos/operacionais

## Dataset

### Meta inicial

Construir dataset com aproximadamente `2 milhões` de barras `1m` vindas do `MT5`.

### Requisitos do dataset canônico

Campos mínimos:

- timestamp
- open
- high
- low
- close
- tick_volume

Campos opcionais:

- spread
- real_volume
- flags do broker

### Splits

Devem ser temporais, nunca aleatórios.

Exemplo:

- treino
- validação
- teste

Sem vazamento temporal.

## Logs JSONL

### Padrão

- um evento por linha
- append-only
- schema versionado

### Eventos v0

- `bar_step`
- `obs_snapshot`
- `policy_output`
- `mask_snapshot`
- `action_exec`
- `slot_open`
- `slot_close`
- `reward_breakdown`
- `oracle_pred`
- `episode_summary`
- `eval_summary`

### Objetivo dos logs

- auditoria total
- debug de reward
- debug de máscaras
- análise de falhas de reentrada
- análise de comportamento de hedge
- ajuste das semânticas após os primeiros runs

## Sizing no v0

Para remover ambiguidade:

### Escolha do v0

Usar posição fixa pura.

Isso significa:

- cada entrada usa `0.01` lote
- não derivar lote a partir de risco por stop
- não calcular tamanho dinâmico neste primeiro ciclo

### Motivo

Isso simplifica:

- reward
- PnL
- análise de logs
- interpretação do comportamento da policy

Sizing dinâmico pode entrar em uma versão posterior.

## Ordem de implementação

### Fase 1

- escrever `SPEC.md`
- definir contratos e schemas

### Fase 2

- implementar esqueleto de `transformer.py`
- implementar esqueleto de `reward_v1.py`
- implementar esqueleto de `policy.py`
- implementar esqueleto de `revival.py`

### Fase 3

- plugar dataset real do `MT5`
- rodar sanity checks
- revisar logs
- ajustar heurísticas semânticas

## Pendências já conhecidas

- lista final exata das `450` features
- pesos dos termos da reward
- thresholds exatos das heurísticas
- horizonte final do `oracle` após primeiras rodadas
- se slippage será incorporado

## Decisões congeladas neste spec

- `XAUUSD`, `1m`
- dataset `MT5`
- `~2 milhões` de barras
- policy `LSTM + GRU`
- `5` heads
- hedge permitido
- `2` slots de tamanho igual
- `0.01` lote por slot no `v0`
- `cooldown` individual por slot
- reward pequena e não normalizada
- observações com normalização robusta
- logging total em `JSONL`
