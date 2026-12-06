import sys
from pathlib import Path

import pandas as pd

from .data import DEV_DIR, ROOT, TEST_DIR, history, load_dev, load_test, season_start
from .pim import build_dataset, dataset_years, final, player_features, player_seasons


def player_names(*folders):
    masters = [pd.read_csv(Path(folder) / "Master.csv") for folder in folders]
    master = pd.concat(masters).dropna(subset=["playerID"]).drop_duplicates("playerID").set_index("playerID")
    return master["firstName"] + " " + master["lastName"]


def predict_pim(dev, test):
    year = int(test["Teams"]["year"].iloc[0])
    test["Master"] = pd.concat([test["Master"], dev["Master"]]).drop_duplicates("playerID")

    train = build_dataset(dev, dataset_years(dev, before=year))
    players = player_features(history(dev, year), season_start(test, year, filter_roster=False))
    players["predicted_PIM"] = final(train, players).clip(0).round().astype(int)
    return year, players


def sanity_checks(dev, test, players):
    last = player_seasons(dev["Scoring"])
    last = last[last["year"] == last["year"].max()]
    print(f"Jogadores no Scoring de teste: {test['Scoring']['playerID'].nunique()} | linhas previstas: {len(players)}")
    print(f"Previsões em falta: {players['predicted_PIM'].isna().sum()} | estreantes: {players['rookie'].sum()}")
    print(f"PIM médio previsto: {players['predicted_PIM'].mean():.1f} | PIM médio real na última época: {last['PIM'].mean():.1f}")
    print(f"PIM por jogo previsto (aproximação: divide pelos jogos da última época): {players['predicted_PIM'].sum() / last['GP'].sum():.2f} | "
          f"PIM por jogo da liga na última época: {last['PIM'].sum() / last['GP'].sum():.2f}")


def main(folder=TEST_DIR):
    dev, test = load_dev(), load_test(folder)
    year, players = predict_pim(dev, test)
    sanity_checks(dev, test, players)

    players["name"] = players["playerID"].map(player_names(DEV_DIR, folder))
    output = ROOT / "outputs" / f"predictions_{year}"
    output.mkdir(parents=True, exist_ok=True)
    players[["playerID", "tmID", "pos", "predicted_PIM"]].to_csv(output / "c_pim.csv", index=False)

    flyers = players[players["tmID"] == "PHI"].sort_values("predicted_PIM", ascending=False)
    flyers = flyers[["playerID", "name", "pos", "rookie", "pim_1", "predicted_PIM"]]
    flyers.to_csv(output / "c_pim_PHI.csv", index=False)

    print(f"\n(c) PIM previsto — Philadelphia Flyers {year}\n{flyers.to_string(index=False)}")
    print(f"\nFicheiros em {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else TEST_DIR)
