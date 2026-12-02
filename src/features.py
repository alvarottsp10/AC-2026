import numpy as np
import pandas as pd

from .data import history, season_start

TEAM_FEATURES = [
    "last_pts_pct", "pts_pct_2y", "last_goal_diff", "last_power_play", "last_penalty_kill", "last_made_playoff",
    "top6_points", "top12_points", "core_plus_minus", "core_age", "core_games", "returning",
    "goalie_save_pct", "goalie_minutes",
    "coach_win_pct", "coach_seasons", "coach_times_fired", "coach_tenure", "recent_coaches",
]


def ratio(a, b):
    return a / b.replace(0, np.nan)


def team_seasons(teams):
    teams = teams.copy()
    teams["pts_pct"] = teams["Pts"] / (2 * teams["G"])
    teams["goal_diff"] = ratio(teams["GF"] - teams["GA"], teams["G"])
    teams["power_play"] = ratio(teams["PPG"], teams["PPC"])
    teams["penalty_kill"] = 1 - ratio(teams["PKG"], teams["PKC"])
    teams["made_playoff"] = teams["playoff"].notna().astype(int)
    return teams.sort_values("year")


def player_seasons(scoring):
    columns = ["GP", "G", "Pts", "PIM", "+/-"]
    return scoring.groupby(["playerID", "year"], as_index=False)[columns].sum().sort_values("year")


def roster_strength(past, start):
    year = start["Teams"]["year"].iloc[0]
    last = player_seasons(past["Scoring"]).groupby("playerID").tail(1).drop(columns="year")
    birth = start["Master"].drop_duplicates("playerID").set_index("playerID")["birthYear"]

    roster = start["Scoring"].drop_duplicates("playerID")
    roster = roster[roster["pos"] != "G"].merge(last, on="playerID", how="left")
    roster["age"] = year - roster["playerID"].map(birth)

    rows = []
    for team, players in roster.groupby("tmID"):
        core = players.nlargest(18, "GP")
        rows.append({
            "tmID": team,
            "top6_points": players["Pts"].nlargest(6).sum(),
            "top12_points": players["Pts"].nlargest(12).sum(),
            "core_plus_minus": core["+/-"].sum(),
            "core_age": core["age"].mean(),
            "core_games": core["GP"].sum(),
        })
    return pd.DataFrame(rows)


def returning_share(past, start):
    scoring = past["Scoring"].merge(past["Teams"][["year", "tmID", "franchID"]], on=["year", "tmID"])
    last_season = scoring[scoring["year"] == scoring.groupby("franchID")["year"].transform("max")]
    top = last_season.sort_values("Pts", ascending=False).groupby("franchID").head(12).copy()

    now = start["Scoring"].merge(start["Teams"][["tmID", "franchID"]], on="tmID")
    still_here = set(zip(now["franchID"], now["playerID"]))
    top["stayed"] = [(f, p) in still_here for f, p in zip(top["franchID"], top["playerID"])]
    return top.groupby("franchID")["stayed"].mean()


def goalie_strength(past, start):
    goalies = past["Goalies"].groupby(["playerID", "year"], as_index=False)[["Min", "GA", "SA"]].sum()
    last = goalies.sort_values("year").groupby("playerID").tail(1).drop(columns="year")

    roster = start["Goalies"].drop_duplicates("playerID").merge(last, on="playerID", how="left")
    starters = roster.sort_values("Min", ascending=False).drop_duplicates("tmID").copy()
    starters["goalie_save_pct"] = 1 - ratio(starters["GA"], starters["SA"])
    starters["goalie_minutes"] = starters["Min"]
    return starters[["tmID", "goalie_save_pct", "goalie_minutes"]]


def coach_tenure(coached, franchise, coach):
    seasons = coached[coached["franchID"] == franchise].groupby("year")["coachID"].apply(set)
    tenure = 0
    for coaches in seasons.sort_index(ascending=False):
        if coach not in coaches:
            break
        tenure += 1
    return tenure


def coach_profile(past, start):
    coached = past["Coaches"].merge(past["Teams"][["year", "tmID", "franchID"]], on=["year", "tmID"])

    career = coached.groupby("coachID").agg(games=("g", "sum"), wins=("w", "sum"), seasons=("year", "nunique"))
    coaches_per_season = coached.groupby(["year", "tmID"])["coachID"].transform("nunique")
    fired = coached[(coached["stint"] == 1) & (coaches_per_season > 1)].groupby("coachID").size()
    coached["recency"] = coached.groupby("franchID")["year"].rank(method="dense", ascending=False)
    recent = coached[coached["recency"] <= 3].groupby("franchID")["coachID"].nunique()

    coaches = start["Coaches"].drop_duplicates("tmID").merge(start["Teams"][["tmID", "franchID"]], on="tmID")
    coach = coaches["coachID"]
    coaches["coach_win_pct"] = coach.map(ratio(career["wins"], career["games"]))
    coaches["coach_seasons"] = coach.map(career["seasons"]).fillna(0)
    coaches["coach_times_fired"] = coach.map(fired).fillna(0)
    coaches["coach_tenure"] = [coach_tenure(coached, f, c) for f, c in zip(coaches["franchID"], coach)]
    coaches["recent_coaches"] = coaches["franchID"].map(recent)
    return coaches[["tmID", "coach_win_pct", "coach_seasons", "coach_times_fired", "coach_tenure", "recent_coaches"]]


def team_features(past, start):
    teams = start["Teams"][["year", "tmID", "franchID", "confID", "divID", "name"]].copy()
    franchise = teams["franchID"]

    seasons = team_seasons(past["Teams"])
    last = seasons.groupby("franchID").tail(1).set_index("franchID")
    for column in ["pts_pct", "goal_diff", "power_play", "penalty_kill", "made_playoff"]:
        teams[f"last_{column}"] = franchise.map(last[column])
    teams["pts_pct_2y"] = franchise.map(seasons.groupby("franchID").tail(2).groupby("franchID")["pts_pct"].mean())
    teams["returning"] = franchise.map(returning_share(past, start))

    for extra in [roster_strength, goalie_strength, coach_profile]:
        teams = teams.merge(extra(past, start), on="tmID", how="left")
    return teams


def team_results(tables, year):
    teams = team_seasons(tables["Teams"][tables["Teams"]["year"] == year])
    coaches = tables["Coaches"][tables["Coaches"]["year"] == year].groupby("tmID")["coachID"].nunique()
    teams["coach_change"] = (teams["tmID"].map(coaches) > 1).astype(int)
    return teams[["tmID", "Pts", "W", "pts_pct", "playoff", "coach_change"]]


def training_years(tables, first=1990, before=None):
    years = sorted(tables["Teams"]["year"].unique())
    return [y for y in years if y >= first and (before is None or y < before)]


def build_dataset(tables, years):
    seasons = []
    for year in years:
        teams = team_features(history(tables, year), season_start(tables, year))
        seasons.append(teams.merge(team_results(tables, year), on="tmID"))
    return pd.concat(seasons, ignore_index=True)
