# AC-2026 — Projeto de Aprendizagem Computacional (Hóquei)

FEUP M.EIC001 2026/27. No dia antes do primeiro jogo de uma nova época, prever:

- **(a)** o ranking final da época regular, **um por conferência** (vencedores de divisão primeiro);
- **(b)** as equipas que vão trocar de treinador;
- **(c)** os minutos de penalização (PIM) de cada jogador na época regular.

## Autores

Álvaro Pacheco (up202207733) e Henrique Gonçalves (up202307344). O trabalho foi desenvolvido em conjunto: base comum, (a) ranking, (b) treinadores, (c) PIM por jogador, notebooks, slides e registo de uso de IA (`docs/AI_USAGE.md`).

## Setup

Python 3.13.2 (versão usada no ambiente virtual; dependências fixadas em `requirements.txt`).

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
python -m src.analysis        # (a) e (b): significância, pesos da Ridge, ablação do plantel, afinação, erros do ranking
python -m src.analysis_pim    # (c): perda dos veteranos e estreantes, erro por grupo
```

Tudo de seguida (cerca de 6 minutos):

```bash
python -m src.evaluate && python -m src.pim && python -m src.predict && python -m src.predict_pim && python -m src.analysis && python -m src.analysis_pim
```

Ordem: `src.pim` e `src.predict_pim` são independentes de `src.evaluate` e `src.predict`, mas o fim do notebook `03_pim.ipynb` lê `outputs/predictions_2010/c_pim_PHI.csv`, escrito por `src.predict_pim`, por isso o notebook 03 corre depois de `src.predict_pim`.

Os comandos de previsão leem `hockey_test_data/`. Para usar outra pasta com Teams, Coaches, Scoring, Goalies e Master: `python -m src.predict caminho/pasta` e `python -m src.predict_pim caminho/pasta`.

## Testes

```bash
python -m pytest tests/ -q
```

`tests/test_leakage.py` verifica que as features de uma época não mudam quando os resultados dessa época (ou de épocas futuras) são alterados. `tests/test_predictions_schema.py` verifica o formato das previsões em `outputs/predictions_2010/` (que estão no repositório; para as regenerar, correr os comandos de previsão).

## Resultados

Ficam em `outputs/` e estão todos versionados no repositório (previsões, validações e figuras), para se poderem consultar sem correr o código:

| Ficheiro | Conteúdo |
|---|---|
| `validation_ranking_{selection,holdout}.csv` | (a): métricas de cada modelo e do baseline |
| `validation_coaches_{selection,holdout}.csv` | (b): métricas dos modelos, do baseline e das políticas `known_only`, `delivered` (a regra entregue) e `excl_known` |
| `validation_pim_{selection,holdout}.csv` | (c): métricas de cada modelo e baseline |
| `validation_significance.csv` | comparações emparelhadas por época (testes de sinais, Wilcoxon e intervalo bootstrap) de (a), (b) e (c) |
| `validation_ablation_roster.csv`, `validation_tuning.csv` | ablação das variáveis do plantel e grelhas de afinação (só anos de seleção) |
| `validation_ranking_errors_holdout.csv`, `validation_pim_error_analysis.csv`, `validation_pim_loss_experiment.csv` | análise dos erros do ranking e do PIM e escolha da perda do modelo dos veteranos |
| `roster_check.csv` | regras de plantel inicial: tamanho, correlação com os pontos e Spearman de seleção |
| `figures/*.png` | figuras dos notebooks e das análises, usadas nos slides |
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
src/stats.py                testes emparelhados (sinais, Wilcoxon, bootstrap) usados nas análises
src/analysis.py             análises de (a) e (b): significância, pesos, ablação do plantel, afinação, erros
src/analysis_pim.py         análises de (c): perda dos veteranos e estreantes, erro por grupo
tests/                      fuga de informação nas features e formato das previsões
notebooks/01_eda.ipynb      análise exploratória
notebooks/02_modelos.ipynb  modelos e resultados de (a) e (b)
notebooks/03_pim.ipynb      EDA, modelos e resultados de (c)
```

## Ideia principal

As features de qualquer época *t* são construídas com duas coisas: o histórico (épocas anteriores a *t*) e a informação de início de época, no mesmo formato do conjunto de teste (equipas, treinador de abertura, plantel e Master). Assim treino, validação e teste usam o mesmo código e não há forma de usar dados da própria época.

Os modelos são escolhidos nos anos de seleção (2000–2003, 2005, 2006) e avaliados uma única vez no holdout (2007–2009).
