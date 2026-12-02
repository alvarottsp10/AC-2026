# AC-2026 — Projeto de Aprendizagem Computacional (Hóquei)

FEUP M.EIC001 2026/27. No dia antes do primeiro jogo de uma nova época, prever:

- **(a)** o ranking final da época regular, **um por conferência** (vencedores de divisão primeiro);
- **(b)** as equipas que vão trocar de treinador durante a época;
- **(c)** os minutos de penalização (PIM) de cada jogador na época regular.

## Divisão do trabalho

| Parte | Estado |
|---|---|
| Base comum: dados, ranking por conferência, análise exploratória | feito |
| (a) ranking e (b) treinadores | feito |
| (c) PIM por jogador | por fazer (Henrique) |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como usar

```bash
python -m src.evaluate                 # validação walk-forward de (a) e (b) + comparação com baselines
python -m src.predict                  # previsões para a época de teste (lê hockey_test_data/)
python -m src.predict caminho/pasta    # ou outra pasta com Teams, Coaches, Scoring, Goalies e Master
```

As previsões ficam em `outputs/predictions_<época>/`:

| Ficheiro | Conteúdo |
|---|---|
| `a_ranking.csv` | ranking por conferência com os pontos previstos |
| `b_coach_changes.csv` | probabilidade de troca de treinador por equipa; `coach_change = 1` marca o conjunto previsto |

## Estrutura

```
docs/                     enunciado + registo de uso de IA (AI_USAGE.md, metodologia AGT)
hockey_development_data/  dados de desenvolvimento (1909–2009, sem 2004)
hockey_test_data/         dados da época de teste (descarregar do Moodle)
src/data.py               leitura dos dados, histórico e informação de início de época
src/ranking.py            ranking por conferência
src/features.py           features de equipas, planteis, guarda-redes e treinadores
src/models.py             baselines e modelos finais
src/evaluate.py           validação walk-forward e métricas
src/predict.py            previsões para a época de teste
notebooks/01_eda.ipynb    análise exploratória
notebooks/02_modelos.ipynb  modelos, resultados e gráficos de (a) e (b)
```

## Ideia principal

As features de qualquer época *t* são construídas com duas coisas: o histórico (épocas anteriores a *t*) e a informação de início de época, no mesmo formato do conjunto de teste (equipas, treinador inicial, plantel inicial e Master). Assim treino, validação e teste usam exatamente o mesmo código e não há forma de usar dados da própria época.
