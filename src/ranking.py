import pandas as pd


# Desempate da classificação real: W. A NHL usa ROW (vitórias sem shootout) desde 2005, que os dados não têm.
def conference_ranking(teams, points="Pts", tiebreak=()):
    order_by = [points, *tiebreak]
    ranked = []
    for _, conference in teams.groupby(["year", "confID"], dropna=False):
        conference = conference.sort_values(order_by, ascending=False)
        if conference["divID"].notna().any():
            leaders = conference.groupby("divID").head(1)
            conference = pd.concat([leaders, conference.drop(leaders.index)])
        ranked.append(conference.assign(rank=range(1, len(conference) + 1)))
    return pd.concat(ranked)
