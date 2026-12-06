import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data import START_COLUMNS, history, load_dev, season_start
from src.features import team_features

YEAR = 2006

# Colunas de resultado de cada tabela (so conhecidas depois da epoca)
# stint nao e resultado: define a primeira equipa/treinador de abertura da epoca
OUTCOMES = {
    "Teams": ["rank", "playoff", "G", "W", "L", "T", "OTL", "Pts", "SoW", "SoL", "GF", "GA", "PIM", "BenchMinor",
              "PPG", "PPC", "SHA", "PKG", "PKC", "SHF"],
    "Coaches": ["notes", "g", "w", "l", "t", "postg", "postw", "postl", "postt"],
    "Scoring": ["GP", "G", "A", "Pts", "PIM", "+/-", "PPG", "PPA", "SHG", "SHA", "GWG", "GTG", "SOG"],
    "Goalies": ["GP", "Min", "W", "L", "T/OL", "ENG", "SHO", "GA", "SA"],
}


@pytest.fixture(scope="module")
def dev():
    return load_dev()


def scramble(tables, year, seed=0):
    rng = np.random.default_rng(seed)
    out = {name: df.copy() for name, df in tables.items()}
    for name, columns in OUTCOMES.items():
        df = out[name]
        rows = df["year"] == year
        for column in columns:
            if column in df and pd.api.types.is_numeric_dtype(df[column]):
                df.loc[rows, column] = rng.permutation(df.loc[rows, column].to_numpy()) * 3 + 7
    return out


def features(tables, year):
    return team_features(history(tables, year), season_start(tables, year)).sort_values("tmID").reset_index(drop=True)


def test_start_columns_have_no_outcomes():
    for name, columns in START_COLUMNS.items():
        assert not set(columns) & set(OUTCOMES[name]), name


def test_features_ignore_season_outcomes(dev):
    assert_frame_equal(features(dev, YEAR), features(scramble(dev, YEAR), YEAR))


def test_check_detects_leak(dev):
    # Controlo: alterar os resultados da epoca anterior TEM de mudar as features (o teste tem poder)
    base = features(dev, YEAR)
    changed = features(scramble(dev, YEAR - 1), YEAR)
    assert not base.equals(changed)


def test_future_seasons_ignored(dev):
    later = {name: df[df["year"] <= YEAR] if "year" in df else df for name, df in dev.items()}
    assert_frame_equal(features(dev, YEAR), features(later, YEAR))
