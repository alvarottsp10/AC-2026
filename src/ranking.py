from functools import lru_cache

import pandas as pd

from .data import DEV_DIR

# Desempate da classificação real (regras da NHL):
#   até 2009-10: pontos, vitórias (W), pontos no confronto direto;
#   desde 2010-11: pontos, ROW (vitórias sem shootout = W - SoW), vitórias, confronto direto.
ROW_FROM = 2010


@lru_cache(maxsize=None)
def head_to_head():
    vs = pd.read_csv(DEV_DIR / "TeamVsTeam.csv")
    vs = vs[vs["lgID"] == "NHL"]
    vs = vs.assign(h2h=2 * vs["W"] + vs["T"].fillna(0) + vs["OTL"].fillna(0))
    return vs.set_index(["year", "tmID", "oppID"])["h2h"]


def h2h_points(teams):
    """Pontos de cada equipa nos jogos contra as equipas com quem está empatada."""
    vs = head_to_head()
    points = pd.Series(0.0, index=teams.index)
    for index, team in teams.iterrows():
        for _, rival in teams.drop(index).iterrows():
            points[index] += vs.get((team["year"], team["tmID"], rival["tmID"]), 0)
    return points


def true_order(conference):
    """Ordena uma conferência pelos pontos reais com os desempates oficiais."""
    conference = conference.copy()
    year = conference["year"].iloc[0]
    sow = conference["SoW"].fillna(0) if "SoW" in conference else 0
    conference["ROW"] = conference["W"] - sow
    keys = ["Pts", "ROW", "W"] if year >= ROW_FROM else ["Pts", "W"]
    conference["h2h"] = 0.0
    for _, tied in conference.groupby(keys):
        if len(tied) > 1:
            conference.loc[tied.index, "h2h"] = h2h_points(tied)
    return conference.sort_values([*keys, "h2h"], ascending=False)


def conference_ranking(teams, points="Pts", tiebreak=()):
    """Ranking por conferência, vencedores de divisão primeiro.

    tiebreak="official" usa os desempates oficiais da NHL (para a classificação real);
    caso contrário ordena por [points, *tiebreak] (para as previsões, onde não há empates).
    """
    ranked = []
    for _, conference in teams.groupby(["year", "confID"], dropna=False):
        if tiebreak == "official":
            conference = true_order(conference)
        else:
            conference = conference.sort_values([points, *tiebreak], ascending=False)
        if conference["divID"].notna().any():
            leaders = conference.groupby("divID").head(1)
            conference = pd.concat([leaders, conference.drop(leaders.index)])
        ranked.append(conference.assign(rank=range(1, len(conference) + 1)))
    return pd.concat(ranked)
