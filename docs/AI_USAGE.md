# Uso de IA Generativa — registo AGT

Metodologia exigida pela UC: **A**cknowledge (onde foi usada), **G**oal (intenção pedagógica), **T**ool (tecnologia).
Acrescentar uma linha por cada utilização relevante.

| Data | A — Onde foi usada | G — Objetivo pedagógico | T — Ferramenta |
|------|--------------------|-------------------------|----------------|
| 2026-11-26 | Leitura do enunciado e exploração inicial dos CSV; proposta de plano de trabalho (fases CRISP-DM) | Compreender o problema, as tabelas e os três alvos antes de implementar | Claude Code (Claude Opus 5.5, Anthropic) |
| 2026-11-27 | Setup do projeto (ambiente, estrutura), `src/data.py`, `src/ranking.py`, `src/targets.py`, notebook `01_eda.ipynb` | Acelerar código de infraestrutura; validar a regra de ranking por conferência contra os dados reais; EDA inicial | Claude Code (Claude Opus 5.5, Anthropic) |
| 2026-11-27 | Engenharia de features (`src/features.py`), modelos e baselines (`src/models.py`), validação walk-forward (`src/evaluation.py`, `src/run_experiments.py`), notebook `02_modelacao.ipynb` | Implementar e comparar abordagens; detetar leakage (ex.: tamanho do plantel); discutir definição do alvo (b) | Claude Code (Claude Opus 5.5, Anthropic) |
| 2026-12-02 | Reescrita do código com versão mais simples (`src/`) para as questões (a) e (b), pipeline de previsão para a época de teste (`src/predict.py`), notebooks `01_eda` e `02_modelos` | Alinhar o pipeline com o formato do conjunto de teste anunciado pelo professor; comparar modelos com baselines | Claude Code (Claude Opus 5.5, Anthropic) |
