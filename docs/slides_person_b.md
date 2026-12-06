# Rascunho de slides — Person B (PIM por jogador, conclusões e anexos)

Continua a numeração dos slides da Person A (1–14). Limite do relatório: 40 slides.

---

## Slide 15 — EDA para (c)
- PIM por jogador e época (2005–2009): média 35,8, mediana 28, máximo 324 (408 desde 1990); 13% com 0 PIM. Distribuição muito assimétrica. Figura: `outputs/figures/c_eda_distribuicao.png`.
- Defesas e alas acumulam mais (média ~41); guarda-redes quase nada (~3). Mais jogos, mais PIM. Figura: `outputs/figures/c_eda_posicao_e_jogos.png`.
- Persistência forte (NHL desde 1990): correlação 0,73 com a época anterior. 16% dos jogadores-época não têm histórico (estreantes). Figura: `outputs/figures/c_eda_persistencia.png`.
- O PIM por jogo da liga cai de 1,24 (1990) para 0,66 (2009), com quebra em 2005. Figura: `outputs/figures/c_eda_tendencia_liga.png`.

---

## Slide 16 — (c) Definição do problema
- Prever o PIM total de cada jogador na época regular, para todos os jogadores do `Scoring` de teste (979 em 2010, incluindo guarda-redes).
- Alvo: soma do PIM de todos os stints do jogador na época; as 52 linhas com PIM vazio ficam fora do treino.
- Regressão. Métricas: MAE (escolha do modelo), RMSE, MAE em log(1+PIM) e Spearman; MAE separado para estreantes e para jogadores com histórico.

## Slide 17 — (c) Preparação dos dados
- Mesmo desenho anti-leakage da parte (a)/(b): histórico (< t) + plantel de início de época (`history`, `season_start`).
- Histórico do jogador: PIM e GP nas 3 últimas épocas, PIM/GP recente com pesos 1 / 0,5 / 0,25, PIM/GP e jogos de carreira, épocas jogadas, anos desde a última época.
- Estilo de jogo (t−1): golos, pontos, golos em power play e em inferioridade numérica por jogo, +/−.
- Biografia (whitelist do Master): idade, altura, peso, mão, anos desde a estreia (`firstNHL`), posição.
- Contexto: PIM/jogo da equipa e da liga na época anterior; PIM/jogo das equipas do treinador de abertura.

## Slide 18 — (c) Montagem experimental
- Walk-forward: para cada época t treina-se com 1990..t−1 e prevê-se t (≈ 1000 jogadores por época).
- Seleção: 2000–2003, 2005, 2006 (escolha do modelo e de `min_samples_leaf`). Holdout: 2007–2009, avaliado uma vez.
- Baselines: PIM da época anterior; PIM/GP de carreira × GP anterior. Estreantes: mediana da posição.
- Modelos: Ridge em log(1+PIM), Gradient Boosting Poisson, Random Forest, modelo em duas partes (GP previsto × PIM/GP previsto).
- Final: Random Forest com erro absoluto (leaf 10, escolhido na seleção: MAE 17,136 contra 17,343 com erro quadrático) para quem tem histórico + Gradient Boosting com erro absoluto só para estreantes. Os modelos de média sobrestimam os estreantes (muitos jogam poucos jogos); com erro absoluto o modelo estima a mediana.

## Slide 19 — (c) Resultados
Seleção (2000–2003, 2005, 2006):

| Modelo | mae | rmse | mae_log | spearman |
|---|---|---|---|---|
| last_season (baseline) | 18,961 | 30,038 | 0,806 | 0,705 |
| career_rate (baseline) | 19,852 | 32,288 | 0,795 | 0,708 |
| poisson_boosting | 18,143 | 26,960 | 0,794 | 0,714 |
| random_forest_leaf10 | 17,621 | 26,032 | 0,778 | 0,731 |
| two_part (GP x PIM/GP) | 17,853 | 26,571 | 0,789 | 0,720 |
| final (forest + rookie model) | 17,136 | 26,393 | 0,735 | 0,734 |

Holdout (2007–2009):

| Modelo | mae | rmse | mae_log | spearman |
|---|---|---|---|---|
| last_season (baseline) | 17,109 | 27,527 | 0,788 | 0,724 |
| career_rate (baseline) | 17,503 | 28,321 | 0,770 | 0,733 |
| poisson_boosting | 15,793 | 23,773 | 0,776 | 0,765 |
| random_forest_leaf10 | 15,806 | 23,820 | 0,770 | 0,767 |
| two_part (GP x PIM/GP) | 15,771 | 23,571 | 0,780 | 0,771 |
| final (forest + rookie model) | 15,038 | 23,911 | 0,706 | 0,769 |

- No holdout o modelo final reduz o MAE em 12% face ao baseline "época anterior" (15,038 contra 17,109); na seleção, 17,136 contra 18,961. Por época, ganha em 6 de 6 (seleção) e 3 de 3 (holdout).
- Figuras: `outputs/figures/c_modelos_vs_baseline.png`, `outputs/figures/c_real_vs_previsto.png`, `outputs/figures/c_importancia.png`.

## Slide 20 — (c) Limitações
- Os jogos que cada jogador vai disputar (lesões, despromoções, trocas) não se conhecem antes da época e explicam grande parte do erro.
- Os valores extremos (lutadores com 200+ PIM) ficam subestimados (ver `c_real_vs_previsto.png`); os alas (L, R) têm o maior erro no holdout (`c_erro_por_grupo_holdout.png`).
- Estreantes: só há biografia e posição, por isso a previsão fica perto da mediana.
- A Ridge em log(1+PIM) é instável no holdout (RMSE muito alto por previsões extremas); fica fora da figura.

---

## Slide 21 — Conclusões
- O desenho "histórico + início de época" garante que treino, validação e teste usam a mesma informação e o mesmo código, sem leakage.
- (a) O ranking da época anterior já explica boa parte do seguinte; o modelo melhora-o pouco e de forma pouco robusta no holdout.
- (b) Entregamos a união: trocas de defeso já conhecidas no dia antes do 1.º jogo + trocas previstas durante a época. As trocas durante a época são quase imprevisíveis; o melhor modelo é o baseline "piores equipas".
- (c) O PIM é um traço estável do jogador; o modelo final melhora claramente o baseline (15,038 contra 17,109 de MAE no holdout).

## Slide 22 — Limitações e trabalho futuro
- Avaliação com poucas épocas de holdout (3), por isso as métricas de (a) e (b) são ruidosas.
- O teste revela quem joga durante a época (plantel completo), o que ajuda (a) e (c); ver `docs/data_contract.md`.
- Trabalho futuro: prever primeiro os jogos de cada jogador (lesões, idade) e usá-los em (c); usar dados de pré-época (trocas, contratos); desempate com ROW se houver dados.

## Slide 23 — Previsões para a época de teste (2010)
Slide pedido pelo professor, com as três perguntas. Previsões feitas com a informação do dia antes do 1.º jogo.

**(a) Ranking por conferência** (posição, equipa, pontos previstos; vencedores de divisão nos 3 primeiros lugares)
- Este: 1 WAS (112) · 2 BUF (101) · 3 PIT (98) · 4 NJD (94) · 5 BOS (92) · 6 NYR (90) · 7 OTT (90) · 8 PHI (89) · 9 MTL (88) · 10 CAR (85) · 11 FLO (84) · 12 TBL (84) · 13 ATL (83) · 14 NYI (77) · 15 TOR (75)
- Oeste: 1 SJS (104) · 2 CHI (101) · 3 VAN (100) · 4 DET (100) · 5 LAK (97) · 6 PHO (96) · 7 NAS (93) · 8 CAL (93) · 9 AND (92) · 10 COL (90) · 11 STL (90) · 12 MIN (86) · 13 DAL (86) · 14 CBS (85) · 15 EDM (69)

**(b) Equipas que mudam de treinador em 2010 (9):**
- Já mudaram no defeso (treinador de abertura novo, conhecido no teste): EDM, CBS, TBL, ATL, NJD, PHO
- Previstas para mudar durante a época: TOR, FLO, NYI

**(c) PIM previsto — jogadores que começam a época nos Philadelphia Flyers**
- Carcillo 199 · Hartnell 113 · Shelley 96 · Walker 80 · Pronger 70 · O'Donnell 62 · Richards 60 · Coburn 58 · Carter 49 · Briere 47 · Meszaros 44 · Powe 43 · Zherdev 43 · Timonen 38 · Van Riemsdyk 30 · Giroux 25 · Carle 23 · Bartulis 22 · Betts 18 · Leino 12 · Nodl 9 · Wellwood 4 · Rinaldo 4 · Holmstrom 2 · Leighton 2 · Boucher 2 · Gustafsson 1 · Bobrovsky 0

---

## Anexo A1 — Features

| Pergunta | Features |
|---|---|
| (a) | `last_pts_pct`, `pts_pct_2y`, `last_goal_diff`, `last_power_play`, `last_penalty_kill`, `last_made_playoff`, `top6_points`, `top12_points`, `core_plus_minus`, `core_age`, `core_games`, `returning`, `goalie_save_pct`, `goalie_minutes`, `coach_win_pct`, `coach_seasons`, `coach_times_fired`, `coach_tenure`, `recent_coaches`, `pts_pct_trend`, `new_players`, `coach_new`, `coach_vs_team`, `last_coach_change` |
| (b) | `last_pts_pct`, `pts_pct_2y`, `pts_pct_trend`, `last_made_playoff`, `returning`, `core_age`, `coach_win_pct`, `coach_vs_team`, `coach_seasons`, `coach_times_fired`, `coach_tenure`, `recent_coaches`, `last_coach_change`, `coach_new` |
| (c) | `pim_1`, `pim_2`, `pim_3`, `gp_1`, `gp_2`, `gp_3`, `pim_pg_1`, `pim_pg_recent`, `career_pim_pg`, `career_gp`, `seasons_played`, `years_since_last`, `nhl_years`, `goals_pg_1`, `points_pg_1`, `plus_minus_1`, `ppg_pg_1`, `shg_pg_1`, `age`, `height`, `weight`, `shoots_left`, `defense`, `goalie`, `rookie`, `team_pim_pg`, `coach_pim_pg`, `league_pim_pg` |
| (c) estreantes | `age`, `height`, `weight`, `shoots_left`, `defense`, `goalie`, `nhl_years`, `team_pim_pg`, `coach_pim_pg`, `league_pim_pg` |

## Anexo A2 — (c) Métricas completas

Seleção:

| Modelo | mae | rmse | mae_log | spearman | mae_rookies | mae_veterans |
|---|---|---|---|---|---|---|
| last_season (baseline) | 18,961 | 30,038 | 0,806 | 0,705 | 13,947 | 19,893 |
| career_rate (baseline) | 19,852 | 32,288 | 0,795 | 0,708 | 13,947 | 20,951 |
| ridge_log | 19,492 | 30,966 | 0,799 | 0,709 | 13,955 | 20,522 |
| poisson_boosting | 18,143 | 26,960 | 0,794 | 0,714 | 15,411 | 18,651 |
| random_forest_leaf5 | 17,705 | 26,110 | 0,780 | 0,726 | 15,678 | 18,082 |
| random_forest_leaf10 | 17,621 | 26,032 | 0,778 | 0,731 | 15,534 | 18,010 |
| random_forest_leaf20 | 17,628 | 26,033 | 0,779 | 0,731 | 15,581 | 18,009 |
| two_part (GP x PIM/GP) | 17,853 | 26,571 | 0,789 | 0,720 | 15,530 | 18,285 |
| final (forest + rookie model) | 17,136 | 26,393 | 0,735 | 0,734 | 13,761 | 17,764 |

Holdout:

| Modelo | mae | rmse | mae_log | spearman | mae_rookies | mae_veterans |
|---|---|---|---|---|---|---|
| last_season (baseline) | 17,109 | 27,527 | 0,788 | 0,724 | 11,343 | 18,184 |
| career_rate (baseline) | 17,503 | 28,321 | 0,770 | 0,733 | 11,343 | 18,652 |
| ridge_log | 19,203 | 95,865 | 0,756 | 0,741 | 11,250 | 20,686 |
| poisson_boosting | 15,793 | 23,773 | 0,776 | 0,765 | 13,928 | 16,141 |
| random_forest_leaf5 | 15,828 | 23,828 | 0,771 | 0,766 | 13,819 | 16,202 |
| random_forest_leaf10 | 15,806 | 23,820 | 0,770 | 0,767 | 13,823 | 16,175 |
| random_forest_leaf20 | 15,796 | 23,844 | 0,771 | 0,767 | 13,771 | 16,173 |
| two_part (GP x PIM/GP) | 15,771 | 23,571 | 0,780 | 0,771 | 13,778 | 16,142 |
| final (forest + rookie model) | 15,038 | 23,911 | 0,706 | 0,769 | 11,071 | 15,777 |

## Anexo A3 — Previsões para 2010: (a) ranking por conferência

Conferência Este:

| # | Equipa | Div | Pontos |
|---|---|---|---|
| 1 | Washington Capitals (WAS) | SE | 112 |
| 2 | Buffalo Sabres (BUF) | NE | 101 |
| 3 | Pittsburgh Penguins (PIT) | AT | 98 |
| 4 | New Jersey Devils (NJD) | AT | 94 |
| 5 | Boston Bruins (BOS) | NE | 92 |
| 6 | New York Rangers (NYR) | AT | 90 |
| 7 | Ottawa Senators (OTT) | NE | 90 |
| 8 | Philadelphia Flyers (PHI) | AT | 89 |
| 9 | Montreal Canadiens (MTL) | NE | 88 |
| 10 | Carolina Hurricanes (CAR) | SE | 85 |
| 11 | Florida Panthers (FLO) | SE | 84 |
| 12 | Tampa Bay Lightning (TBL) | SE | 84 |
| 13 | Atlanta Thrashers (ATL) | SE | 83 |
| 14 | New York Islanders (NYI) | AT | 77 |
| 15 | Toronto Maple Leafs (TOR) | NE | 75 |

Conferência Oeste:

| # | Equipa | Div | Pontos |
|---|---|---|---|
| 1 | San Jose Sharks (SJS) | PC | 104 |
| 2 | Chicago Blackhawks (CHI) | CE | 101 |
| 3 | Vancouver Canucks (VAN) | NW | 100 |
| 4 | Detroit Red Wings (DET) | CE | 100 |
| 5 | Los Angeles Kings (LAK) | PC | 97 |
| 6 | Phoenix Coyotes (PHO) | PC | 96 |
| 7 | Nashville Predators (NAS) | CE | 93 |
| 8 | Calgary Flames (CAL) | NW | 93 |
| 9 | Anaheim Ducks (AND) | PC | 92 |
| 10 | Colorado Avalanche (COL) | NW | 90 |
| 11 | St. Louis Blues (STL) | CE | 90 |
| 12 | Minnesota Wild (MIN) | NW | 86 |
| 13 | Dallas Stars (DAL) | PC | 86 |
| 14 | Columbus Blue Jackets (CBS) | CE | 85 |
| 15 | Edmonton Oilers (EDM) | NW | 69 |

## Anexo A4 — Previsões para 2010: (b) mudança de treinador

Resposta entregue: a união (9 equipas) das trocas de defeso já conhecidas com as 5 equipas com maior score de troca durante a época (k = média histórica de trocas a meio da época). Tabela das previstas durante a época: O score é "1 − % de pontos da época anterior", não uma probabilidade calibrada.

| Equipa | Treinador de abertura | Treinador novo no defeso | Score |
|---|---|---|---|
| Edmonton Oilers (EDM) | renneto01c | sim | 0,622 |
| Columbus Blue Jackets (CBS) | arniesc01c | sim | 0,518 |
| Toronto Maple Leafs (TOR) | wilsoro02c | não | 0,549 |
| Florida Panthers (FLO) | deboepe01c | não | 0,530 |
| New York Islanders (NYI) | gordosc01c | não | 0,518 |

Informação já conhecida no dia antes do 1.º jogo (treinador de abertura diferente do da época anterior):

| Equipa | Treinador de abertura |
|---|---|
| Edmonton Oilers (EDM) | renneto01c |
| Columbus Blue Jackets (CBS) | arniesc01c |
| Tampa Bay Lightning (TBL) | bouchgu01c |
| Atlanta Thrashers (ATL) | ramsacr01c |
| New Jersey Devils (NJD) | maclejo01c |
| Phoenix Coyotes (PHO) | tippeda01c |

## Anexo A5 — Previsões para 2010: (c) PIM dos Philadelphia Flyers

| Jogador | Pos | PIM última época | PIM previsto | Jogador | Pos | PIM última época | PIM previsto |
|---|---|---|---|---|---|---|---|
| Daniel Carcillo | L | 207 | 199 |  James Van Riemsdyk | L | 30 | 30 |
| Scott Hartnell | R | 155 | 113 |  Claude Giroux | R | 23 | 25 |
| Jody Shelley | L | 115 | 96 |  Matt Carle | D | 16 | 23 |
| Matt Walker | D | 90 | 80 |  Oskars Bartulis | D | 28 | 22 |
| Chris Pronger | D | 79 | 70 |  Blair Betts | C | 14 | 18 |
| Sean O'Donnell | D | 70 | 62 |  Ville Leino | L | 10 | 12 |
| Mike Richards | C | 79 | 60 |  Andreas Nodl | R | 0 | 9 |
| Braydon Coburn | D | 54 | 58 |  Eric Wellwood | L |  | 4 |
| Jeff Carter | C | 38 | 49 |  Zac Rinaldo | C |  | 4 |
| Danny Briere | C | 71 | 47 |  Ben Holmstrom | C |  | 2 |
| Andrej Meszaros | D | 50 | 44 |  Michael Leighton | G | 0 | 2 |
| Darroll Powe | C | 54 | 43 |  Brian Boucher | G | 2 | 2 |
| Nikolai Zherdev | R | 39 | 43 |  Erik Gustafsson | D |  | 1 |
| Kimmo Timonen | D | 50 | 38 |  Sergei Bobrovsky | G |  | 0 |

Figura: `outputs/figures/c_previsoes_PHI.png`. Ficheiro completo (979 jogadores): `outputs/predictions_2010/c_pim.csv`.

## Anexo A6 — Contrato de dados
- Teste (2010): Teams, Coaches (treinador de abertura), Scoring (um registo por jogador que joga, sem estatísticas), Goalies, Master (só jogadores novos). Detalhe em `docs/data_contract.md`.
- Do Master só se usam `playerID, coachID, birthYear, height, weight, shootCatch, pos, firstNHL`.
- Decisões sem resposta do professor: (b) = união das trocas de defeso conhecidas com as previstas durante a época; (c) = todos os jogadores do teste, incluindo guarda-redes, avaliado com MAE. Justificação em `docs/data_contract.md`.
