import pandas as pd
import pytest

from src.data import ROOT, TEST_DIR

OUT = ROOT / "outputs" / "predictions_2010"


def read(name):
    path = OUT / name
    if not path.exists():
        pytest.skip(f"{path} nao existe (correr src.predict / src.predict_pim)")
    return pd.read_csv(path)


def test_ranking():
    df = read("a_ranking.csv")
    assert list(df.columns) == ["confID", "rank", "tmID", "name", "divID", "points"]
    assert not df.isna().any().any()
    assert df["tmID"].is_unique
    teams = pd.read_csv(TEST_DIR / "Teams.csv")
    assert set(df["tmID"]) == set(teams["tmID"])
    for _, group in df.groupby("confID"):
        assert sorted(group["rank"]) == list(range(1, len(group) + 1))


def test_coach_changes():
    df = read("b_coach_changes.csv")
    assert {"tmID", "name", "coachID", "change_probability", "coach_change"} <= set(df.columns)
    assert df["tmID"].is_unique
    assert df[["tmID", "coachID", "change_probability", "coach_change"]].notna().all().all()
    assert df["change_probability"].between(0, 1).all()
    assert set(df["coach_change"]) <= {0, 1}
    teams = pd.read_csv(TEST_DIR / "Teams.csv")
    assert set(df["tmID"]) == set(teams["tmID"])
    coaches = pd.read_csv(TEST_DIR / "Coaches.csv").drop_duplicates("tmID").set_index("tmID")["coachID"]
    assert (df.set_index("tmID")["coachID"] == coaches.reindex(df["tmID"]).to_numpy()).all()


def test_pim():
    df = read("c_pim.csv")
    assert list(df.columns) == ["playerID", "tmID", "pos", "predicted_PIM"]
    assert df["playerID"].is_unique
    assert df["predicted_PIM"].notna().all() and (df["predicted_PIM"] >= 0).all()
    scoring = pd.read_csv(TEST_DIR / "Scoring.csv")
    assert set(df["playerID"]) == set(scoring["playerID"])


def test_pim_phi():
    df = read("c_pim_PHI.csv")
    assert {"playerID", "predicted_PIM"} <= set(df.columns)
    assert df["playerID"].is_unique and df["predicted_PIM"].notna().all()
