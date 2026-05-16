# Perfis de Modulação por Segmento (Clustering DTW)

Modelo para construção de perfis horários de modulação por segmento de cliente em portfólios de comercializadora de energia (ACL), usando **clustering com DTW (Dynamic Time Warping)** sobre perfis de desvio + decomposição determinística perfil × PLD.

> Aplicado em produção numa comercializadora do ACL. Versão pública usa dados sintéticos. O modelo foi **adotado como política comercial diferenciada por segmento** após backtest com R² ≈ 0,5.

---

## O problema

No ACL, a modulação de cada cliente depende do **perfil horário de consumo** dele. Clientes industriais, comerciais, hospitais e supermercados têm perfis radicalmente diferentes — e essa diferença se traduz em ganho ou perda de modulação no fim do mês.

Para **precificar contratos** corretamente, a comercializadora precisa estimar antecipadamente o impacto de modulação de cada perfil. Uma abordagem ingênua aplica a mesma modulação média do book para todos os clientes — o que distorce o pricing entre segmentos.

Este repo implementa uma abordagem por **perfis de desvio segmentados**, com duas alternativas:
1. **Segmentação por rótulo de negócio** (Indústria, Comércio, etc.) + submercado
2. **Clustering DTW** sobre os perfis horários de desvio (data-driven, ignorando rótulos)

E compara as duas via backtest, escolhendo cenários P25/P50/P75 dos cenários de PLD forward.

---

## Decomposição

Para cada cliente $i$ no segmento $s$:

$$\text{Modulação}_{i,h} = \delta_{s,h} \cdot V_i \cdot \text{PLD}_h$$

Onde:
- $\delta_{s,h}$ = **perfil de desvio horário** do segmento $s$ na hora $h$, normalizado por unidade de volume
- $V_i$ = volume médio do cliente $i$ (MWh)
- $\text{PLD}_h$ = preço horário (realizado ou cenário)

O perfil de desvio $\delta_{s,h}$ é construído a partir do histórico:

$$\delta_{s,h} = \frac{1}{N_s} \sum_{i \in s} \frac{\text{FLAT}_i - \text{Consumo}_{i,h}}{V_i}$$

> **Não é regressão**, é decomposição determinística. Não há R² no sentido de ajuste — o R² do backtest mede a **capacidade preditiva** do perfil agregado quando aplicado a clientes que não estavam na construção do perfil (out-of-sample).

---

## Pipeline

```
Histórico de consumo horário     ─┐
por cliente + segmento           │
                                  ├─→ Perfil de desvio δ_{s,h} por:
Volume médio V_i por cliente     ─┤    (a) Segmento × Submercado × Sazonalidade
                                  │    (b) Cluster DTW × Sazonalidade
                                  ↓
                          Cenários de PLD forward (P25/P50/P75)
                                  ↓
                          Backtest: M̂ vs M_real (out-of-sample)
                                  ↓
                          MAE / Bias / R² por configuração
                                  ↓
                          Política comercial: usa Seg/subm + P75 (vencedor)
```

---

## Por que DTW

DTW (Dynamic Time Warping) é uma métrica de distância entre séries temporais que tolera **deslocamentos locais no tempo**. Para perfis horários, isso captura o fato de que dois clientes podem ter padrões similares de pico/vale mesmo se o horário exato do pico difere em 1-2 horas.

Comparado à distância euclidiana ponto-a-ponto:
- Euclidiana penaliza fortemente deslocamentos pequenos (dois picos de 1h diferentes parecem muito distantes)
- DTW alinha os padrões antes de medir, capturando similaridade estrutural

Para o caso de uso (agrupar clientes por padrão de consumo), DTW é tecnicamente mais apropriada — mas no backtest empírico, **segmentação por rótulo de negócio venceu** o clustering DTW (mostrado mais adiante). Resultado interessante: rótulos humanos carregam informação que clustering puro não recupera.

---

## Backtest

Out-of-sample com 80/20 (treino calcula perfis, teste valida M̂). Métricas (com dados sintéticos parecidos com os reais):

| Configuração | MAE (R$/MWh) | Bias | R² |
|--------------|-------------:|-----:|---:|
| Seg/subm + Histórico (FLAT do book) | 7.62 | -0.54 | **0.56** |
| Seg/subm + P25 | 23.92 | -23.31 | -2.97 |
| Seg/subm + P50 | 11.52 | -7.50 | -0.07 |
| **Seg/subm + P75** | **8.11** | **-1.07** | **0.49** |
| DTW + P50 | 12.17 | -8.51 | -0.26 |

**Vencedor**: `Seg/subm + P75`.

### Por que P75 vence em vez de P50 (mediana)?

Resultado contraintuitivo, mas explicável:
- O **perfil de desvio** tende a **subestimar** o módulo do consumo em momentos extremos (clientes têm horas de pico mais agudas do que a média do segmento).
- O **PLD P50** está estatisticamente no "meio da distribuição".
- Usar **PLD P75** (cenário mais alto) **compensa** parcialmente a subestimação do perfil — os dois erros se cancelam em parte.

Não é "ajuste de viés" cosmético: é uma combinação **estrutural** que emerge do backtest. P75 venceu por compensação de erros perfil × PLD, não por sorte. Esse tipo de descoberta é o que o backtest serve para encontrar.

---

## Estrutura

```
perfis-modulacao-dtw/
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── synth_data.py      # Gera 200 clientes em 8 segmentos sintéticos
│   ├── perfis.py          # Construção de perfis δ_{s,h} (segmento e cluster)
│   ├── dtw.py             # Distância DTW e clustering hierárquico
│   ├── projecao.py        # Aplica perfil × volume × PLD para prever modulação
│   └── backtest.py        # Backtest out-of-sample, MAE/Bias/R²
├── notebooks/
│   ├── 01_construcao_perfis.ipynb
│   ├── 02_clustering_dtw.ipynb
│   └── 03_backtest_comparativo.ipynb
└── docs/
    └── metodologia.md
```

---

## Sobre o autor

Analista de dados/energia em comercializadora do ACL. O modelo foi aplicado em portfólio real com 234 clientes em 17 segmentos, e adotado como política comercial diferenciada. Esta versão pública preserva a metodologia com dados sintéticos.

## Licença

MIT.
