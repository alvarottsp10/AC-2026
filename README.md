# AC-2026 — Projeto de Aprendizagem Computacional (Hóquei)

FEUP M.EIC001 2026/27. No dia antes do primeiro jogo de uma nova época, prever:

- **(a)** o ranking final da época regular, **um por conferência** (vencedores de divisão primeiro);
- **(b)** as equipas que vão trocar de treinador;
- **(c)** os minutos de penalização (PIM) de cada jogador na época regular.

## Divisão do trabalho

| Parte | Responsável | Ficheiros |
|---|---|---|
| Base comum, (a) ranking e (b) treinadores | Person A | `src/config.py`, `src/data.py`, `src/ranking.py`, `src/features.py`, `src/models.py`, `src/evaluate.py`, `src/predict.py`, notebooks `01`, `02` |
| (c) PIM por jogador, README, registo de IA | Person B | `src/pim.py`, `src/predict_pim.py`, notebook `03`, `docs/AI_USAGE.md` |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como usar

Uma pergunta de cada vez:

```bash
python -m src.evaluate        # (a) e (b): validação walk-forward (seleção + holdout)
python -m src.pim             # (c): validação walk-forward (seleção + holdout)
python -m src.predict         # (a) e (b): previsões para a época de teste
python -m src.predict_pim     # (c): previsões para a época de teste
```

Tudo de seguida (cerca de 4 minutos):

```bash
python -m src.evaluate && python -m src.pim && python -m src.predict && python -m src.predict_pim
```

Os comandos de previsão leem `hockey_test_data/`. Para usar outra pasta com Teams, Coaches, Scoring, Goalies e Master: `python -m src.predict caminho/pasta` e `python -m src.predict_pim caminho/pasta`.

## Resultados

Ficam em `outputs/`:

| Ficheiro | Conteúdo |
|---|---|
| `validation_*.csv` | métricas de validação de cada modelo e baseline |
| `figures/*.png` | figuras dos notebooks usadas nos slides |
| `predictions_2010/a_ranking.csv` | ranking por conferência com os pontos previstos |
| `predictions_2010/b_coach_changes.csv` | probabilidade de troca de treinador por equipa e conjunto previsto |
| `predictions_2010/c_pim.csv` | PIM previsto de cada jogador (`playerID, tmID, pos, predicted_PIM`) |
| `predictions_2010/c_pim_PHI.csv` | PIM previsto dos jogadores dos Philadelphia Flyers (slide de previsões) |

## Estrutura

```
docs/                       enunciado, contrato de dados, rascunhos dos slides, registo de uso de IA (AGT)
hockey_development_data/    dados de desenvolvimento (1909–2009, sem 2004)
hockey_test_data/           dados da época de teste (2010)
src/config.py               anos de seleção/holdout e opções partilhadas
src/data.py                 leitura dos dados, histórico e informação de início de época
src/ranking.py              ranking por conferência
src/features.py             features de equipas, planteis, guarda-redes e treinadores
src/models.py               baselines e modelos de (a) e (b)
src/evaluate.py             validação de (a) e (b)
src/predict.py              previsões de (a) e (b)
src/pim.py                  features, baselines, modelos e validação de (c)
src/predict_pim.py          previsões de (c)
notebooks/01_eda.ipynb      análise exploratória
notebooks/02_modelos.ipynb  modelos e resultados de (a) e (b)
notebooks/03_pim.ipynb      EDA, modelos e resultados de (c)
```

## Ideia principal

As features de qualquer época *t* são construídas com duas coisas: o histórico (épocas anteriores a *t*) e a informação de início de época, no mesmo formato do conjunto de teste (equipas, treinador de abertura, plantel e Master). Assim treino, validação e teste usam o mesmo código e não há forma de usar dados da própria época.

Os modelos são escolhidos nos anos de seleção (2000–2003, 2005, 2006) e avaliados uma única vez no holdout (2007–2009).
