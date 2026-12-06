# Contrato de dados

## Person A

### Esquema do conjunto de teste (verificado em `hockey_test_data/`, época 2010)

| Tabela | Colunas nos ficheiros reais | Obrigatórias em `src/data.py` (`REQUIRED`) | Notas |
|---|---|---|---|
| Teams.csv | year, lgID, tmID, franchID, confID, divID, name | year, tmID, franchID, confID | 30 equipas; idêntico às equipas de 2009 do desenvolvimento |
| Coaches.csv | coachID, year, tmID, lgID | coachID, year, tmID | 30 linhas: um treinador por equipa, o de abertura; opcional (sem ele, `coach_*` ficam NaN) |
| Scoring.csv | playerID, year, tmID, lgID, pos | playerID, year, tmID | 979 linhas, uma por jogador (cerca de 32,6 por equipa); sem stint, GP nem estatísticas |
| Goalies.csv | playerID, year, tmID, lgID | playerID, year, tmID | idem, todos os guarda-redes que jogam; opcional |
| Master.csv | colunas completas, 150 linhas | playerID, birthYear | só jogadores novos; `predict` junta-o ao Master de desenvolvimento; opcional |

Regras de leitura:
- só se usa `lgID == "NHL"`;
- do Master só se aceitam as colunas da whitelist (`playerID, coachID, birthYear, height, weight, shootCatch, pos, firstNHL`); nada de colunas de resultado ou com informação futura;
- `check_schema` falha com `ValueError: Dados de teste invalidos em <pasta>: ...` a listar ficheiros em falta e colunas em falta (testado com uma cópia sem `Teams.csv` e com `Scoring.csv` sem `tmID`);
- o resultado é escrito em `outputs/predictions_<ano>/a_ranking.csv` e `b_coach_changes.csv` (`python -m src.predict [pasta]`).

### Definição do plantel inicial

Plantel inicial = todos os jogadores que jogam na época pela primeira equipa (stint 1), **sem filtro de jogos** (`ROSTER_RULE = "all"`). Razão: o `Scoring` e o `Goalies` de teste têm exatamente este formato (um registo por jogador que joga na época, sem stint nem GP), por isso o desenvolvimento é construído da mesma forma. As outras regras (`gp`, `gp_or_prior`, `prior`) continuam selecionáveis em `src/config.py`; `ROSTER_MIN_GP` só afeta essas regras.

**O conjunto de teste revela quem joga durante a época.** O tamanho do plantel inicial correlaciona-se com a % de pontos, porque as equipas piores usam mais jogadores. Valores medidos em `outputs/roster_check.csv` (anos 1995-2009):

| Regra | Tamanho médio | Correlação com pts_pct | Correlação (2005 em diante) | Spearman (seleção) |
|---|---|---|---|---|
| all (omissão) | 32,5 | -0,53 | -0,52 | 0,629 |
| gp >= 10 | 26,8 | -0,49 | -0,47 | 0,604 |
| gp >= 20 | 24,3 | -0,29 | -0,23 | 0,615 |
| gp >= 30 | 22,3 | -0,09 | -0,15 | 0,568 |
| gp >= 41 | 20,2 | 0,12 | 0,03 | 0,564 |

O Spearman de seleção usa o modelo final com alpha 100 (valores de `outputs/roster_check.csv`, reproduzidos por `python -m src.evaluate`/`src.analysis`). É uma propriedade dos dados de teste, não uma fuga criada por nós: usamos exatamente a informação que o teste fornece. Mantém-se como nota de EDA. O efeito nas métricas de seleção é pequeno (Spearman entre 0,56 e 0,63; `all` é a melhor).

### Alvos de (b)

| Alvo | Definição | Observável no teste? |
|---|---|---|
| `coach_change_mid` (omissão) | a equipa tem mais de um treinador na época | não: é o que se prevê |
| `coach_change_off` | o treinador de abertura é diferente do último treinador da franquia na época anterior | sim, pelo `Coaches` de teste (treinador de abertura) |
| `coach_change_any` | mid ou off | parcialmente (a parte off) |

Em `predict`, as equipas com mudança off aparecem com `known = 1`; as restantes são ordenadas pelo modelo de mid. Em `change_probability`, para o modelo final de mid (baseline "piores equipas") o valor é um score `1 - pts_pct anterior`, não uma probabilidade calibrada.

### Limitações conhecidas

- **Desempate:** o ranking real usa os desempates oficiais da NHL (`tiebreak="official"` em `src/ranking.py`): até 2009-10, pontos, vitórias (W) e pontos no confronto direto (`TeamVsTeam`); a partir de 2010-11, pontos, ROW (= W − SoW, vitórias sem shootout), W e confronto direto. Com esta regra o top-8 coincide com o playoff real em todas as 15 épocas desde 1994 (o empate MTL/FLO de 2008 é resolvido pelo confronto direto, a favor de MTL). Nas previsões a ordenação é pelos pontos previstos, que na prática não empatam.
- **TeamsHalf** só cobre 1916-1920 e não é usado.
- **Stint:** em desenvolvimento a equipa do jogador é a do stint 1. O teste tem uma linha por jogador, que assumimos ser a primeira equipa.
- **Troca a meio da época** tem poucos casos (cerca de 6 por época na seleção e 5 no holdout), logo as métricas de (b) mid são muito ruidosas.

### Dúvidas em aberto e decisão por omissão

Até haver resposta do professor, o projeto segue estas decisões. Se a resposta for diferente, a coluna "Se não" diz o que muda.

| # | Dúvida | Decisão por omissão | Porquê | Se não |
|---|---|---|---|---|
| 1 | O plantel de teste inclui jogadores que só entram durante a época? | Sim: `ROSTER_RULE = "all"` | O `Scoring` de teste tem 32,6 jogadores por equipa, igual a "todos os que jogam" no desenvolvimento (32,1-32,6), não a um plantel de abertura (~23) | Mudar `ROSTER_RULE` em `src/config.py` para `gp` ou `gp_or_prior` |
| 2 | Jogadores trocados aparecem na primeira equipa? | Sim: equipa do stint 1 | Uma linha por jogador, sem stint; 979 jogadores em 2010 contra 978 em 2008 | (a)/(b): contar o jogador na equipa indicada. (c): prever sempre o PIM total da época do jogador, em todas as equipas |
| 3 | (b) é troca a meio da época ou qualquer troca? | Entregar a união: trocas de defeso conhecidas (`known = 1`) + trocas a meio previstas (`coach_change_any`) | O `Coaches` de teste dá o treinador de abertura, por isso as trocas de defeso são factos, não previsões | Só a meio da época: entregar a coluna `coach_change` |
| 4 | Como se desempatam equipas com os mesmos pontos? | Regras oficiais da NHL por época (ver Limitações) | Reproduz o playoff real em 15 de 15 épocas | Mudar `true_order` em `src/ranking.py` |

Na apresentação, as métricas de "any" não devem ser lidas como capacidade do modelo: o F1 de ~0,67 vem sobretudo das trocas de defeso já conhecidas. As trocas a meio da época são quase imprevisíveis (F1 de holdout 0,14-0,21).

### Decisão de (b): regra entregue (registo)

Comparação feita **na seleção** (2000-2003, 2005, 2006), alvo `coach_change_any`, F1 (`outputs/validation_coaches_selection.csv` e `_holdout.csv`):

| Política | F1 seleção | F1 holdout |
|---|---|---|
| `known_only` (só trocas de defeso conhecidas) | 0,673 | 0,784 |
| `delivered` (conhecidas + as k piores equipas, escolhidas entre todas; regra de `src/predict.py`) | **0,738** | 0,689 |
| `excl_known` (as k escolhem-se só entre equipas sem troca conhecida) | 0,715 | 0,667 |
| melhor modelo (`off_first + hist_gradient_boosting`) | 0,695 | 0,667 |

Foi entregue `delivered` porque é a melhor na seleção, que é onde se escolhe. **Nota de honestidade:** no holdout, `known_only` é melhor (0,784 contra 0,689), ou seja, a parte prevista a meio da época não acrescentou nada nessas 3 épocas. Não alterámos a decisão depois de ver o holdout, para não o usar na escolha. A diferença também não é conclusiva: `delivered` ganha a `known_only` em 5 de 6 épocas na seleção e perde em 3 de 3 no holdout (`outputs/validation_significance.csv`; nas 9 épocas F1 0,714 contra 0,697, p = 1,0). Para as trocas a meio da época, os modelos ficam perto do acaso (AUC de holdout entre 0,46 e 0,58) e o ganho de (b) any vem das trocas de defeso conhecidas. O ficheiro `b_coach_changes.csv` identifica as duas partes (`known` e `coach_change`), por isso qualquer das leituras do enunciado pode ser usada.

### Email para o professor (rascunho)

> Assunto: AC 2026/27 — dúvidas sobre o projeto de hóquei
>
> Boa tarde, Professor. Temos quatro dúvidas sobre os dados de teste e os alvos. Indicamos a interpretação que estamos a seguir; se não houver indicação em contrário, mantemo-la.
>
> 1. O `Scoring.csv` de teste tem cerca de 33 jogadores por equipa, o que corresponde a todos os que jogam durante a época (incluindo quem entra a meio). É intencional? Estamos a usá-lo assim.
> 2. Os jogadores trocados a meio da época aparecem na primeira equipa por onde jogam? Assumimos que sim, e em (c) prevemos o PIM total da época do jogador.
> 3. Em (b), "equipas que vão mudar de treinador" inclui as mudanças feitas antes da época (visíveis no `Coaches.csv` de teste, que traz o treinador de abertura) ou só as mudanças durante a época? Vamos entregar as duas, identificadas separadamente.
> 4. Para o ranking real, usamos os desempates oficiais da NHL: pontos, vitórias e confronto direto (com ROW a partir de 2010-11). Está correto?
>
> Obrigado,
> [nomes do grupo]

## Person B

### Respostas já dadas pelo professor

| Tema | Resposta | Fonte |
|---|---|---|
| Momento da previsão | Dia antes do 1.º jogo da nova época; as previsões são para essa época | Mensagem do professor (fase final) |
| Formato de (a) | Se o teste tiver `confID`, **um ranking por conferência**; as divisões (`divID`) podem alterar a ordem por pontos | Clarificação do professor sobre a pergunta (a) |
| Formato do teste | Teams (year, lgID, tmID, franchID, confID, divID, name), Coaches (coachID, year, tmID, lgID), Scoring (playerID, year, tmID, lgID, pos), Goalies (playerID, year, tmID, lgID), Master (todas as colunas) | Mensagem do professor (fase final) |
| Jogadores de (c) | Prever o PIM da época regular de cada jogador; no slide de previsões só os jogadores que começam a época nos Philadelphia Flyers (`franchID == tmID == "PHI"`) | Mensagem do professor (fase final) |
| Entrega | Apresentação final + código até 6 de dezembro, com um slide extra com as previsões das três perguntas; feedback a 9 de dezembro | Mensagem do professor (fase final) |

### Decisões para (c)

- **Jogadores previstos:** todos os do `Scoring` de teste (979 linhas, uma por jogador), **incluindo guarda-redes** (`pos = G`), porque o enunciado pede o PIM de cada jogador. Em desenvolvimento usam-se os jogadores do plantel construído por `season_start` (a mesma regra da Person A).
- **Alvo:** soma do PIM de todos os stints do jogador na época (`season_results` em `src/pim.py`). As 52 linhas NHL desde 1990 com PIM vazio ficam fora do treino.
- **Master:** só se usam colunas da whitelist da Person A (`birthYear`, `height`, `weight`, `shootCatch`, `pos`, `firstNHL`). `firstNHL` serve para "anos desde a estreia", que é conhecido antes da época. `lastNHL`, `hofID` e `death*` nunca são usados.
- **Master de teste:** só traz os 150 jogadores novos, por isso `predict_pim` junta-o ao Master de desenvolvimento, tal como `predict`.
- **Nomes dos jogadores:** são lidos do Master completo só para mostrar no slide; não entram no modelo.
- **Equipa do jogador:** a do `Scoring` de teste, que assumimos ser a de início de época (igual à pergunta 2 da Person A).

### Decisões tomadas (sem resposta do professor)

Não foi possível confirmar com o professor. As decisões seguem o enunciado ("prever no dia antes do 1.º jogo da época") e o que a Person A implementou:

| Dúvida | Decisão | Porquê |
|---|---|---|
| (a) um ranking ou um por conferência? | Um ranking por conferência, com os vencedores de divisão à frente | Clarificação do professor; o teste tem `confID` e `divID` |
| (b) troca a meio da época, no defeso ou ambas? | Igual à decisão 3 da Person A: **entregar a união** (`coach_change_any`), com as trocas de defeso já conhecidas (`known = 1`) e as trocas previstas durante a época identificadas em separado | O `Coaches` de teste dá o treinador de abertura, por isso as trocas de defeso são factos e só as trocas durante a época são previsão; mostrando as duas cobre-se qualquer leitura do enunciado |
| (c) que jogadores? | Todos os do `Scoring` de teste (979), **incluindo guarda-redes**; no slide só os dos Flyers | O enunciado pede o PIM de *cada* jogador; os guarda-redes estão no `Scoring` com `pos = G`; o professor pediu só os Flyers no slide |
| (c) que métrica? | **MAE** para escolher o modelo; RMSE, MAE em log(1+PIM) e Spearman também reportados | O PIM é muito assimétrico; o MAE não é dominado pelos poucos jogadores com 200+ PIM e lê-se em minutos |
