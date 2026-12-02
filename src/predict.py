import sys
import warnings
from pathlib import Path

import pandas as pd

from .data import ROOT, TEST_DIR, history, load_dev, load_test, season_start
from .features import build_dataset, team_features, training_years
from .models import expected_changes, final_coach, final_points, pick_changes
from .ranking import conference_ranking

warnings.filterwarnings("ignore")

GAMES = 82


def predict_season(dev, test):
    year = int(test["Teams"]["year"].iloc[0])
    test["Master"] = pd.concat([test["Master"], dev["Master"]]).drop_duplicates("playerID")

    train = build_dataset(dev, training_years(dev, before=year))
    teams = team_features(history(dev, year), season_start(test, year))

    teams["pts_pct"] = final_points(train, teams)
    teams["points"] = (teams["pts_pct"] * 2 * GAMES).round().astype(int)
    ranking = conference_ranking(teams, "pts_pct")[["confID", "rank", "tmID", "name", "divID", "points"]]

    teams["change_probability"] = final_coach(train, teams)
    teams["coach_change"] = pick_changes(teams["change_probability"], expected_changes(train, len(teams)))
    coaches = (teams.merge(test["Coaches"][["tmID", "coachID"]].drop_duplicates("tmID"), on="tmID", how="left")
               .sort_values("change_probability", ascending=False)
               [["tmID", "name", "coachID", "change_probability", "coach_change"]])

    return year, ranking, coaches


def main(folder=TEST_DIR):
    dev, test = load_dev(), load_test(folder)
    year, ranking, coaches = predict_season(dev, test)

    output = ROOT / "outputs" / f"predictions_{year}"
    output.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(output / "a_ranking.csv", index=False)
    coaches.to_csv(output / "b_coach_changes.csv", index=False)

    print(f"Época {year}\n\n(a) Ranking por conferência")
    for conference, table in ranking.groupby("confID"):
        print(f"\n{conference}\n{table.drop(columns='confID').to_string(index=False)}")
    print(f"\n(b) Equipas que vão mudar de treinador\n{coaches[coaches['coach_change'] == 1].round(2).to_string(index=False)}")
    print(f"\nFicheiros em {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_DIR)
