import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import ROOT, history, load_dev, season_start

warnings.filterwarnings("ignore")

FEATURES = [
    "pim_1", "pim_2", "pim_3", "gp_1", "gp_2", "gp_3", "pim_pg_1", "pim_pg_recent",
    "career_pim_pg", "career_gp", "seasons_played", "years_since_last", "nhl_years",
    "goals_pg_1", "points_pg_1", "plus_minus_1", "ppg_pg_1", "shg_pg_1",
    "age", "height", "weight", "shoots_left", "defense", "goalie", "rookie",
    "team_pim_pg", "coach_pim_pg", "league_pim_pg",
]

ROOKIE_FEATURES = ["age", "height", "weight", "shoots_left", "defense", "goalie", "nhl_years",
                   "team_pim_pg", "coach_pim_pg", "league_pim_pg"]

RECENT_WEIGHTS = {1: 1.0, 2: 0.5, 3: 0.25}


def ratio(a, b):
    return a / b.replace(0, np.nan)


def player_seasons(scoring):
    stats = ["GP", "G", "Pts", "PIM", "+/-", "PPG", "SHG"]
    return scoring.groupby(["playerID", "year"], as_index=False)[stats].sum(min_count=1).sort_values("year")


def last_seasons(seasons):
    seasons = seasons.copy()
    seasons["back"] = seasons.groupby("playerID").cumcount(ascending=False) + 1
    recent = seasons[seasons["back"] <= 3]
    table = recent.pivot(index="playerID", columns="back", values=["PIM", "GP", "G", "Pts", "+/-", "PPG", "SHG", "year"])
    table.columns = [f"{stat}_{back}" for stat, back in table.columns]

    weights = recent["back"].map(RECENT_WEIGHTS)
    weighted = recent.assign(w_pim=weights * recent["PIM"], w_gp=weights * recent["GP"])
    sums = weighted.groupby("playerID")[["w_pim", "w_gp"]].sum()
    table["pim_pg_recent"] = ratio(sums["w_pim"], sums["w_gp"])
    return table


def coach_pim(past):
    teams = past["Teams"].assign(pim_pg=lambda t: ratio(t["PIM"], t["G"]))
    coached = past["Coaches"].merge(teams[["year", "tmID", "pim_pg"]], on=["year", "tmID"])
    return coached.groupby("coachID")["pim_pg"].mean()


def player_features(past, start):
    year = start["Teams"]["year"].iloc[0]
    seasons = player_seasons(past["Scoring"])
    last = last_seasons(seasons)
    career = seasons.groupby("playerID")[["PIM", "GP"]].sum()

    players = start["Scoring"].drop_duplicates("playerID")[["playerID", "year", "tmID", "pos"]].copy()
    player = players["playerID"]
    for back in (1, 2, 3):
        players[f"pim_{back}"] = player.map(last[f"PIM_{back}"])
        players[f"gp_{back}"] = player.map(last[f"GP_{back}"])
    players["pim_pg_1"] = ratio(players["pim_1"], players["gp_1"])
    players["pim_pg_recent"] = player.map(last["pim_pg_recent"])
    players["goals_pg_1"] = ratio(player.map(last["G_1"]), players["gp_1"])
    players["points_pg_1"] = ratio(player.map(last["Pts_1"]), players["gp_1"])
    players["plus_minus_1"] = player.map(last["+/-_1"])
    players["ppg_pg_1"] = ratio(player.map(last["PPG_1"]), players["gp_1"])
    players["shg_pg_1"] = ratio(player.map(last["SHG_1"]), players["gp_1"])
    players["career_pim_pg"] = player.map(ratio(career["PIM"], career["GP"]))
    players["career_gp"] = player.map(career["GP"]).fillna(0)
    players["seasons_played"] = player.map(seasons.groupby("playerID").size()).fillna(0)
    players["years_since_last"] = year - player.map(last["year_1"])
    players["rookie"] = (players["seasons_played"] == 0).astype(int)

    bio = start["Master"].drop_duplicates("playerID").set_index("playerID")
    players["pos"] = players["pos"].fillna(player.map(bio["pos"]))
    players["age"] = year - player.map(bio["birthYear"])
    players["height"] = player.map(bio["height"])
    players["weight"] = player.map(bio["weight"])
    players["shoots_left"] = (player.map(bio["shootCatch"]) == "L").astype(int)
    players["nhl_years"] = year - player.map(bio["firstNHL"])
    players["defense"] = players["pos"].str.startswith("D").fillna(False).astype(int)
    players["goalie"] = players["pos"].str.startswith("G").fillna(False).astype(int)

    team_pim = past["Teams"].sort_values("year").groupby("franchID").tail(1).set_index("franchID")
    franchise = players["tmID"].map(start["Teams"].set_index("tmID")["franchID"])
    players["team_pim_pg"] = franchise.map(ratio(team_pim["PIM"], team_pim["G"]))
    opening_coach = start["Coaches"].drop_duplicates("tmID").set_index("tmID")["coachID"]
    players["coach_pim_pg"] = players["tmID"].map(opening_coach).map(coach_pim(past))
    last_league = seasons[seasons["year"] == seasons["year"].max()]
    players["league_pim_pg"] = last_league["PIM"].sum() / last_league["GP"].sum()
    return players


def season_results(tables, year):
    scoring = tables["Scoring"][tables["Scoring"]["year"] == year]
    results = scoring.groupby("playerID").agg(PIM=("PIM", lambda x: x.sum(min_count=1)), GP=("GP", "sum"))
    return results.dropna(subset=["PIM"]).reset_index()


def build_dataset(tables, years):
    seasons = []
    for year in years:
        players = player_features(history(tables, year), season_start(tables, year))
        seasons.append(players.merge(season_results(tables, year), on="playerID"))
    return pd.concat(seasons, ignore_index=True)


def dataset_years(tables, before=None):
    years = sorted(tables["Teams"]["year"].unique())
    return [y for y in years if y >= config.TRAIN_FROM and (before is None or y < before)]


def position_median(train, test):
    # Posição 'F' (avançado genérico) e 'W' (ala) não distinguem C/L/R: usam a mediana de todos os avançados
    rookies = train[train["rookie"] == 1]
    first = rookies["pos"].str[0]
    by_position = rookies.groupby(first)["PIM"].median()
    by_position["F"] = rookies.loc[first.isin(["C", "L", "R", "F", "W"]), "PIM"].median()
    by_position["W"] = by_position["F"]
    return test["pos"].str[0].map(by_position).fillna(rookies["PIM"].median())


def last_season(train, test):
    return test["pim_1"].fillna(position_median(train, test)).to_numpy()


def career_rate(train, test):
    return (test["career_pim_pg"] * test["gp_1"]).fillna(position_median(train, test)).to_numpy()


def linear(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def forest(leaf, criterion="squared_error", trees=300):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(trees, min_samples_leaf=leaf, max_features=0.5, criterion=criterion,
                                               random_state=0, n_jobs=-1))


def boosting(loss="poisson", depth=4):
    return HistGradientBoostingRegressor(loss=loss, max_depth=depth, learning_rate=0.05, max_iter=300,
                                         min_samples_leaf=30, random_state=0)


def fitted(model, train, features=FEATURES, target="PIM"):
    return model.fit(train[features], train[target])


def ridge_log(train, test):
    model = linear(Ridge(alpha=10)).fit(train[FEATURES], np.log1p(train["PIM"]))
    return np.expm1(model.predict(test[FEATURES]))


def poisson(train, test):
    return fitted(boosting(), train).predict(test[FEATURES])


def random_forest(train, test, leaf=10, criterion="squared_error", trees=300):
    return fitted(forest(leaf, criterion, trees), train).predict(test[FEATURES])


def two_part(train, test):
    games = fitted(boosting("poisson"), train, target="GP").predict(test[FEATURES])
    played = train[train["GP"] > 0].assign(rate=lambda d: d["PIM"] / d["GP"])
    rate = boosting("squared_error").fit(played[FEATURES], played["rate"], sample_weight=played["GP"])
    return games * rate.predict(test[FEATURES])


def rookie_model(train, test):
    rookies = train[train["rookie"] == 1]
    return fitted(boosting("absolute_error"), rookies, ROOKIE_FEATURES).predict(test[ROOKIE_FEATURES])


def veteran_model(train, test):
    # Floresta com erro absoluto (escolhida só com os anos de seleção: MAE 17.136 vs 17.343 com erro quadrático)
    return random_forest(train, test, leaf=10, criterion="absolute_error", trees=100)


def final(train, test):
    veterans = veteran_model(train, test)
    return np.where(test["rookie"] == 1, rookie_model(train, test), veterans)


MODELS = {
    "last_season (baseline)": last_season,
    "career_rate (baseline)": career_rate,
    "ridge_log": ridge_log,
    "poisson_boosting": poisson,
    "random_forest_leaf5": lambda train, test: random_forest(train, test, leaf=5),
    "random_forest_leaf10": lambda train, test: random_forest(train, test, leaf=10),
    "random_forest_leaf20": lambda train, test: random_forest(train, test, leaf=20),
    "two_part (GP x PIM/GP)": two_part,
    "final (forest + rookie model)": final,
}


def walk_forward(data, years, predict):
    seasons = []
    for year in years:
        train, test = data[data["year"] < year], data[data["year"] == year]
        seasons.append(test.assign(prediction=np.clip(predict(train, test), 0, None)))
    return pd.concat(seasons, ignore_index=True)


def scores(season):
    error = season["prediction"] - season["PIM"]
    rookies = season["rookie"] == 1
    return pd.Series({
        "mae": error.abs().mean(),
        "rmse": np.sqrt((error ** 2).mean()),
        "mae_log": (np.log1p(season["prediction"]) - np.log1p(season["PIM"])).abs().mean(),
        "spearman": spearmanr(season["prediction"], season["PIM"]).statistic,
        "mae_rookies": error[rookies].abs().mean(),
        "mae_veterans": error[~rookies].abs().mean(),
    })


def evaluate(data, years, models=MODELS):
    return pd.DataFrame({name: scores(walk_forward(data, years, predict)) for name, predict in models.items()}).T


def main():
    dev = load_dev()
    data = build_dataset(dev, dataset_years(dev))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    for period, years in [("selection", config.SELECTION_YEARS), ("holdout", config.HOLDOUT_YEARS)]:
        results = evaluate(data, years)
        results.to_csv(output / f"validation_pim_{period}.csv")
        print(f"\n(c) PIM — {period} {years}\n{results.round(3).to_string()}")


if __name__ == "__main__":
    main()
