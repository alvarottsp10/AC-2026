import warnings

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score

from . import config
from .data import ROOT, load_dev, season_start
from .features import build_dataset, team_results, training_years
from .models import COACH_MODELS, COACH_POLICIES, POINTS_MODELS, expected_changes, pick_changes
from .ranking import conference_ranking

warnings.filterwarnings("ignore")

PERIODS = {"selection": config.SELECTION_YEARS, "holdout": config.HOLDOUT_YEARS}
ROSTER_RULES = [("all", 0), ("gp", 10), ("gp", 20), ("gp", 30), ("gp", 41), ("prior", 0), ("gp_or_prior", 10)]


def walk_forward(data, years, predict):
    seasons = []
    for year in years:
        train, test = data[data["year"] < year], data[data["year"] == year]
        seasons.append(test.assign(prediction=predict(train, test)))
    return pd.concat(seasons, ignore_index=True)


def ranking_scores(season):
    season = season.assign(
        true_rank=conference_ranking(season, "Pts", tiebreak="official")["rank"],
        predicted_rank=conference_ranking(season, "prediction")["rank"],
    )
    rows = []
    for _, conference in season.groupby(["year", "confID"]):
        playoff_true = set(conference.loc[conference["true_rank"] <= 8, "tmID"])
        playoff_predicted = set(conference.loc[conference["predicted_rank"] <= 8, "tmID"])
        rows.append({
            "spearman": spearmanr(conference["true_rank"], conference["predicted_rank"]).statistic,
            "rank_error": (conference["true_rank"] - conference["predicted_rank"]).abs().mean(),
            "playoff_hits": len(playoff_true & playoff_predicted) / 8,
        })
    scores = pd.DataFrame(rows).mean()
    scores["pts_pct_error"] = mean_absolute_error(season["pts_pct"], season["prediction"])
    return scores


def coach_scores(season, target, picks=False):
    # picks=True: a previsão já é 0/1 (política de escolha), sem AUC
    if picks:
        chosen = season["prediction"].astype(int)
    else:
        chosen = season.groupby("year", group_keys=False).apply(
            lambda year: pick_changes(year["prediction"], year["how_many"].iloc[0]))
    truth = season[target]
    return pd.Series({
        "auc": float("nan") if picks else roc_auc_score(truth, season["prediction"]),
        "precision": precision_score(truth, chosen),
        "recall": recall_score(truth, chosen),
        "f1": f1_score(truth, chosen),
        "hits_per_season": (chosen & truth).sum() / season["year"].nunique(),
        "changes_per_season": truth.sum() / season["year"].nunique(),
    })


def evaluate_ranking(teams, years):
    return pd.DataFrame({
        name: ranking_scores(walk_forward(teams, years, predict))
        for name, predict in POINTS_MODELS.items()
    }).T


def evaluate_coaches(teams, years, target):
    how_many = {year: expected_changes(teams[teams["year"] < year], (teams["year"] == year).sum(), target)
                for year in years}
    results = {}
    for name, predict in COACH_MODELS.items():
        if name.startswith("off_first") and target == "coach_change_mid":
            continue
        season = walk_forward(teams, years, lambda train, test: predict(train, test, target))
        results[name] = coach_scores(season.assign(how_many=season["year"].map(how_many)), target)
    if target == "coach_change_any":
        for name, policy in COACH_POLICIES.items():
            season = walk_forward(teams, years, policy)
            results[name] = coach_scores(season, target, picks=True)
    return pd.DataFrame(results).T


def roster_check(dev):
    years = training_years(dev, first=1995)
    results = {}
    for rule, min_gp in ROSTER_RULES:
        size = pd.concat([
            season_start(dev, year, rule=rule, min_gp=min_gp)["Scoring"].drop_duplicates("playerID")
            .groupby("tmID").size().rename("size").reset_index().assign(year=year)
            for year in years])
        outcome = pd.concat([team_results(dev, year).assign(year=year) for year in years])
        both = outcome.merge(size, on=["year", "tmID"])
        teams = build_dataset(dev, training_years(dev), rule=rule, min_gp=min_gp)
        scores = ranking_scores(walk_forward(teams, config.SELECTION_YEARS, POINTS_MODELS["final (ridge + last_season)"]))
        results[f"{rule}_{min_gp}"] = pd.Series({
            "roster_size": both["size"].mean(),
            "corr_pts_pct": both["size"].corr(both["pts_pct"]),
            "corr_pts_pct_2005_on": both[both["year"] >= 2005]["size"].corr(both[both["year"] >= 2005]["pts_pct"]),
            **{f"selection_{k}": v for k, v in scores.items()},
        })
    return pd.DataFrame(results).T


def main():
    dev = load_dev()
    teams = build_dataset(dev, training_years(dev))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)

    print(f"Alvo (b) por omissao: {config.COACH_TARGET}; plantel: {config.ROSTER_RULE}")
    for period, years in PERIODS.items():
        results = evaluate_ranking(teams, years)
        results.to_csv(output / f"validation_ranking_{period}.csv")
        print(f"\n(a) Ranking por conferência - {period} {years}\n{results.round(3).to_string()}")

    for period, years in PERIODS.items():
        results = pd.concat({target: evaluate_coaches(teams, years, target) for target in config.COACH_TARGETS},
                            names=["target", "model"])
        results.to_csv(output / f"validation_coaches_{period}.csv")
        print(f"\n(b) Mudança de treinador - {period} {years}\n{results.round(3).to_string()}")

    check = roster_check(dev)
    check.to_csv(output / "roster_check.csv")
    print(f"\nDefinição do plantel inicial (anos de seleção)\n{check.round(3).to_string()}")


if __name__ == "__main__":
    main()
