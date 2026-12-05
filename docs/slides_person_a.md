# Rascunho de slides — Person A (ranking e mudança de treinador)

Limite do relatório: 40 slides, IF = 1 por aluno.

---

## Slide 1 — Capa
- Título: Previsão de época na NHL: ranking por conferência e mudança de treinador
- Alunos (IF = 1 cada): [Nome Aluno A], [Nome Aluno B]
- Unidade curricular, ano letivo, docente: [preencher]

---

## Slide 2 — Domínio
- NHL: 30 equipas, 2 conferências (EC, WC), 6 divisões, 82 jogos; 8 equipas por conferência vão ao playoff (vencedores de divisão primeiro).
- Dados 1909-2009 (inclui NHA, PCHA, WCHL, WHA; usamos só NHL desde 1990; sem a época 2004).
- Tabelas: Teams, Coaches, Scoring, Goalies, Master. Teste: época 2010.
- Perguntas: (a) ranking por conferência, (b) que equipas mudam de treinador.

---

## Slide 3 — Metodologia (CRISP-DM)
- Compreensão do negócio: previsões feitas antes do 1.º jogo.
- Compreensão dos dados: notebook `01_eda` (figuras em `outputs/figures/eda_*`).
- Preparação: `src/data.py`, `src/features.py` (features por equipa e época).
- Modelação: `src/models.py`; avaliação: `src/evaluate.py`; implementação: `src/predict.py`.
- Anti-leakage: "histórico + início de época". Features da época t só usam épocas < t e o que o teste dá (equipas, treinador de abertura, plantel de quem joga, Master). Do Master só a whitelist (`playerID, coachID, birthYear, height, weight, shootCatch, pos, firstNHL`).

---

## Slide 4 — EDA para (a) e (b)
- (a) A % de pontos da época anterior explica boa parte da seguinte (correlação ~0,6). Figura: `outputs/figures/eda_a_epoca_anterior.png`.
- (a) Plantel inicial maior, equipa pior (correlação -0,53): o teste revela quem joga. Figura: `outputs/figures/eda_a_plantel_vs_pts.png`.
- (b) Cerca de 5-6 equipas por época trocam de treinador a meio da época; mais depois de épocas más. Figuras: `outputs/figures/eda_b_trocas_por_epoca.png`, `outputs/figures/eda_b_trocas_vs_epoca_anterior.png`.

---

## Slide 5 — (a) Definição do problema
- Prever o ranking final por conferência (1 a 15), com vencedores de divisão à frente.
- Alvo de modelação: % de pontos (`Pts / 2G`); depois aplica-se a regra de ranking.
- Métricas: Spearman por conferência, erro médio de posição, acertos nos 8 do playoff, erro de pts_pct.
- Ranking real com os desempates oficiais da NHL: pontos, vitórias, confronto direto (ROW a partir de 2010-11). Reproduz o playoff real em 15 de 15 épocas.

## Slide 6 — (a) Preparação dos dados
- Features: % de pontos (último ano, média 2 anos, tendência), diferença de golos, PP/PK, playoff anterior; pontos dos 6 e 12 melhores, +/- e idade do núcleo, % que continua; guarda-redes titular (% defesas encolhida); treinador.
- Plantel inicial: todos os que jogam na época, sem filtro de jogos (igual ao teste).
- Treino desde 1990.

## Slide 7 — (a) Montagem experimental
- Walk-forward: para cada época t treina-se com 1990..t-1 e prevê-se t.
- Seleção: 2000-2003, 2005, 2006 (escolha de alpha da Ridge = 100 e peso do blend = 0,75). Holdout: 2007-2009, só para reportar.
- Baseline: "igual à época anterior". Modelos: Ridge, Random Forest, HistGradientBoosting, final (0,75 Ridge + 0,25 época anterior).

## Slide 8 — (a) Resultados
Seleção (2000-2003, 2005, 2006):

| Modelo | spearman | rank_error | playoff_hits | pts_pct_error |
|---|---|---|---|---|
| last_season (baseline) | 0,535 | 3,200 | 0,719 | 0,070 |
| ridge | 0,613 | 2,789 | 0,719 | 0,062 |
| random_forest | 0,574 | 2,956 | 0,740 | 0,061 |
| hist_gradient_boosting | 0,576 | 2,944 | 0,729 | 0,064 |
| final (ridge + last_season) | 0,629 | 2,744 | 0,760 | 0,060 |

Holdout (2007-2009):

| Modelo | spearman | rank_error | playoff_hits | pts_pct_error |
|---|---|---|---|---|
| last_season (baseline) | 0,438 | 3,600 | 0,646 | 0,063 |
| ridge | 0,454 | 3,556 | 0,667 | 0,055 |
| random_forest | 0,425 | 3,756 | 0,688 | 0,058 |
| hist_gradient_boosting | 0,435 | 3,844 | 0,667 | 0,057 |
| final (ridge + last_season) | 0,479 | 3,533 | 0,667 | 0,056 |

Figuras: `outputs/figures/a_modelos_vs_baseline.png`, `outputs/figures/a_ranking_exemplo_2009.png`.

## Slide 9 — (a) Limitações
- Holdout claramente pior que a seleção para todos os modelos (anos mais difíceis, só 3 épocas): ganho sobre o baseline modesto e pouco robusto.
- Plantel do teste revela quem joga durante a época, incluindo quem entra a meio: usamos essa informação porque é a que o teste dá (assumido; por confirmar com o professor).
- Lesões, trocas e sorte não são previsíveis.

---

## Slide 10 — (b) Definição do problema
- Prever que equipas mudam de treinador. Alvo por omissão: troca a meio da época (`coach_change_mid`). Variante `coach_change_any` (inclui defeso, observável no `Coaches` de teste: treinador de abertura).
- Previsão: as k equipas mais prováveis, com k = média histórica de trocas (cerca de 6 para mid, 11 para any).
- Resposta entregue para 2010: união das trocas de defeso já conhecidas pelo treinador de abertura (EDM, CBS, TBL, ATL, NJD, PHO) com as trocas a meio previstas (EDM, CBS, TOR, FLO, NYI) = 9 equipas. Se o professor quiser só as trocas a meio, entrega-se `coach_change`.
- Métricas: AUC, precision, recall, F1, acertos por época.

## Slide 11 — (b) Preparação dos dados
- Features de treinador: % vitórias na carreira, épocas, antiguidade, vezes despedido, nº de treinadores recentes, treinador de abertura novo.
- Features de equipa: % de pontos, tendência, playoff anterior, % que continua, idade do núcleo.

## Slide 12 — (b) Montagem experimental
- Mesma divisão: seleção (2000-2003, 2005, 2006) e holdout (2007-2009), walk-forward.
- Baseline: "piores equipas despedem" (1 - % pontos anterior). Modelos: logística, Random Forest, HGB; para any, "off_first" (mudanças conhecidas à frente + modelo de mid).
- Escolha do modelo final só na seleção: mid = baseline; any = off_first + HGB.

## Slide 13 — (b) Resultados
Seleção, alvo mid (6,3 trocas por época):

| Modelo | auc | precision | recall | f1 |
|---|---|---|---|---|
| worst_teams (baseline, final) | 0,587 | 0,400 | 0,316 | 0,353 |
| logistic | 0,593 | 0,333 | 0,263 | 0,294 |
| random_forest | 0,579 | 0,367 | 0,289 | 0,324 |
| hist_gradient_boosting | 0,616 | 0,367 | 0,289 | 0,324 |

Holdout, alvo mid (4,7 trocas por época):

| Modelo | auc | precision | recall | f1 |
|---|---|---|---|---|
| worst_teams (baseline, final) | 0,462 | 0,133 | 0,143 | 0,138 |
| logistic | 0,519 | 0,133 | 0,143 | 0,138 |
| random_forest | 0,473 | 0,200 | 0,214 | 0,207 |
| hist_gradient_boosting | 0,549 | 0,133 | 0,143 | 0,138 |

Seleção, alvo any (11,5 trocas por época):

| Modelo | auc | precision | recall | f1 |
|---|---|---|---|---|
| worst_teams (baseline) | 0,616 | 0,486 | 0,507 | 0,496 |
| logistic | 0,804 | 0,639 | 0,667 | 0,652 |
| random_forest | 0,783 | 0,653 | 0,681 | 0,667 |
| hist_gradient_boosting | 0,814 | 0,653 | 0,681 | 0,667 |
| off_first + worst_teams | 0,816 | 0,653 | 0,681 | 0,667 |
| off_first + logistic | 0,795 | 0,639 | 0,667 | 0,652 |
| off_first + hist_gradient_boosting (final) | 0,806 | 0,681 | 0,710 | 0,695 |

Holdout, alvo any (10,3 trocas por época):

| Modelo | auc | precision | recall | f1 |
|---|---|---|---|---|
| worst_teams (baseline) | 0,539 | 0,371 | 0,419 | 0,394 |
| logistic | 0,797 | 0,600 | 0,677 | 0,636 |
| random_forest | 0,781 | 0,629 | 0,710 | 0,667 |
| hist_gradient_boosting | 0,769 | 0,600 | 0,677 | 0,636 |
| off_first + worst_teams | 0,813 | 0,600 | 0,677 | 0,636 |
| off_first + logistic | 0,805 | 0,600 | 0,677 | 0,636 |
| off_first + hist_gradient_boosting (final) | 0,822 | 0,629 | 0,710 | 0,667 |

Figuras: `outputs/figures/b_modelos_vs_baseline.png`, `outputs/figures/b_pesos_logistica.png`.

## Slide 14 — (b) Limitações
- Troca a meio da época: muito poucos casos (4-6 por época), AUC perto do acaso no holdout; nenhum modelo supera claramente o baseline.
- O ganho em any vem sobretudo das trocas de defeso, observáveis no `Coaches` de teste (pressupõe que o teste traz o treinador de abertura, como verificado).
- `change_probability` do modelo final de mid é um score, não uma probabilidade calibrada.
- Alvo exato do professor por confirmar (mid ou any): entregamos as duas partes identificadas (`known`, `coach_change`). O F1 de any (~0,67) vem sobretudo das trocas de defeso conhecidas, não da capacidade do modelo.
- Dúvidas em aberto e decisões por omissão: `docs/data_contract.md`.
