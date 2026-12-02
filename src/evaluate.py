import warnings

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score

from .data import ROOT, load_dev
from .features import build_dataset, training_years
from .models import COACH_MODELS, POINTS_MODELS, expected_changes, pick_changes
from .ranking import conference_ranking

warnings.filterwarnings("ignore")

TEST_YEARS = [2000, 2001, 2002, 2003, 2005, 2006, 2007, 2008, 2009]


def walk_forward(data, years, predict):
    seasons = []
    for year in years:
        train, test = data[data["year"] < year], data[data["year"] == year]
        seasons.append(test.assign(prediction=predict(train, test)))
    return pd.concat(seasons, ignore_index=True)


def ranking_scores(season):
    season = season.assign(
        true_rank=conference_ranking(season, "Pts", tiebreak=["W"])["rank"],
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


def coach_scores(season):
    chosen = season.groupby("year", group_keys=False).apply(
        lambda year: pick_changes(year["prediction"], year["how_many"].iloc[0]))
    truth = season["coach_change"]
    return pd.Series({
        "auc": roc_auc_score(truth, season["prediction"]),
        "precision": precision_score(truth, chosen),
        "recall": recall_score(truth, chosen),
        "f1": f1_score(truth, chosen),
        "hits_per_season": (chosen & truth).sum() / season["year"].nunique(),
        "changes_per_season": truth.sum() / season["year"].nunique(),
    })


def evaluate_ranking(teams):
    return pd.DataFrame({
        name: ranking_scores(walk_forward(teams, TEST_YEARS, predict))
        for name, predict in POINTS_MODELS.items()
    }).T


def evaluate_coaches(teams):
    how_many = {year: expected_changes(teams[teams["year"] < year], 30) for year in TEST_YEARS}
    results = {}
    for name, predict in COACH_MODELS.items():
        season = walk_forward(teams, TEST_YEARS, predict)
        results[name] = coach_scores(season.assign(how_many=season["year"].map(how_many)))
    return pd.DataFrame(results).T


def main():
    dev = load_dev()
    teams = build_dataset(dev, training_years(dev))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)

    for title, evaluate, file in [
        ("(a) Ranking por conferência", evaluate_ranking, "validation_ranking.csv"),
        ("(b) Mudança de treinador durante a época", evaluate_coaches, "validation_coaches.csv"),
    ]:
        results = evaluate(teams)
        results.to_csv(output / file)
        print(f"\n{title}\n{results.round(3).to_string()}")


if __name__ == "__main__":
    main()
