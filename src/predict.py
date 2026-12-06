import sys
import warnings
from pathlib import Path

import pandas as pd

from . import config
from .data import ROOT, TEST_DIR, history, load_dev, load_test, season_start
from .features import build_dataset, team_features, training_years
from .models import delivered, expected_changes, final_coach, final_points, pick_changes
from .ranking import conference_ranking

warnings.filterwarnings("ignore")

GAMES = 82


def predict_season(dev, test):
    year = int(test["Teams"]["year"].iloc[0])
    target = config.COACH_TARGET
    test["Master"] = pd.concat([test["Master"], dev["Master"]]).drop_duplicates("playerID")

    train = build_dataset(dev, training_years(dev, before=year))
    teams = team_features(history(dev, year), season_start(test, year, filter_roster=False))

    teams["pts_pct"] = final_points(train, teams)
    teams["points"] = (teams["pts_pct"] * 2 * GAMES).round().astype(int)
    ranking = conference_ranking(teams, "pts_pct")[["confID", "rank", "tmID", "name", "divID", "points"]]

    # Mudança na pré-época: treinador de abertura diferente do último treinador da franquia (conhecida, sem modelo)
    opening = test["Coaches"].reindex(columns=["tmID", "coachID"]).drop_duplicates("tmID")
    teams = teams.merge(opening, on="tmID", how="left", suffixes=("_drop", ""))
    known = teams["coachID"].notna() & teams["coach_new"].notna()
    teams["coach_change_off"] = teams["coach_new"].where(known).astype("Int64")
    teams["known"] = (teams["coach_change_off"] == 1).fillna(False).astype(int)

    teams["change_probability"] = final_coach(train, teams, target)
    teams["coach_change"] = pick_changes(teams["change_probability"], expected_changes(train, len(teams), target))
    # Regra final de (b): a mesma política 'delivered' validada em src.evaluate
    teams["coach_change_any"] = delivered(train, teams)
    coaches = teams.sort_values(["known", "change_probability"], ascending=False)[
        ["tmID", "name", "coachID", "change_probability", "coach_change", "coach_change_off", "known", "coach_change_any"]]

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
    changes = coaches[coaches["coach_change_any"] == 1]
    print(f"\n(b) Equipas que vão mudar de treinador (known=1: mudança já conhecida na pré-época)\n"
          f"{changes.round(2).to_string(index=False)}")
    print(f"\nFicheiros em {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_DIR)
